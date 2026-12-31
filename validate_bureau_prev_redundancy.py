"""
外部征信数据源验证：引入 bureau 与 previous_application 构建独立交叉冗余，实测单源/多源受攻击下的表现。

数据与真实性声明：
- bureau.csv（170,016,717 字节，SHA256=9d7991...）与 previous_application.csv（404,973,293 字节，
  SHA256=5046cd...）来自 HuggingFace 两个独立公开镜像 Rohanerk/home-credit-default-risk 与 minhSpaceX/home_credit，
  两镜像 LFS SHA256（oid）逐位一致，本地文件亦通过同一 SHA256 强校验（download_home_credit.py --external）。
- 这是 Home Credit Group 公开竞赛数据，不是工商银行生产数据，也不是合成数据。

特征边界（全部 31 列均为数值型，零独热列、零申请表单自声明字段）：
- 完全不含申请表单的自报收入、工作年限、职业、雇主、学历、车房、子女、婚姻、住房、性别，
  也不含当前申请的契约派生比率（annuity_to_credit、credit_to_goods）。
- age_years 来自 DAYS_BIRTH（身份证件出生日期）。
- EXT_SOURCE_1/2/3：外部信用评分（申请时银行查询所得，非表单填写值；缺失按训练折中位数填补并保留模型可识别的标准化偏移）。
- bureau 聚合（15 列）：按 SK_ID_CURR 汇总该客户在其他信贷机构的历史信贷记录——
  信贷笔数、Active 笔数、Bad debt/Sold 笔数、最大/平均逾期天数、逾期笔数(>0 天)、严重逾期笔数(>30 天)、
  单笔最大逾期金额、当前逾期金额合计、信贷总额、未偿债务合计、月供合计、债务/信贷比、
  距最近一笔征信信贷的天数、b_has_record 是否覆盖标志。
- previous_application 聚合（13 列）：只取 DAYS_DECISION <= 0（实读核验全部 <= -2，严格早于当前申请）的本机构历史申请——
  历史申请次数、被拒率、取消率、通过率、距最近一次决策天数、平均申请额、平均批贷额、平均月供、平均期限、
  历史批贷/申请比、最近一次决策是否为 Refused、p_has_record 标志。
- 所有聚合均为确定性行级变换，不使用 TARGET 拟合；缺失值填补中位数与 StandardScaler 均只在训练折拟合，防泄漏。

预注册假设与判据（跑前写定）：
- H1（独立历史记录有区分力，交叉冗余提升无表单模型 AUC）：
  M_cross_all（L1+bureau+prevapp）测试 AUC 均值比 M_ext_only（仅 L1）高至少 0.015；
  且 M_bureau_only 与 M_prevapp_only 中至少一个 AUC 均值 >= 0.66（独立表单独有区分力的警戒线）。
- H2（交叉冗余在外部信用分单源被攻击时实质降低逃逸，且非冗余模型对 EXT 攻击隔离）：
  场景 S2（测试集所有非缺失 EXT_SOURCE_1/2/3 被抬高 +0.10，截断到 [0,1]，模拟外部评分被做高）下，
  原被拒真实违约目标（各模型自身训练 q0.80 线）的逃逸率：M_cross_all 必须比 M_ext_only 低至少 10 个百分点；
  同时 M_bureau_only 与 M_prevapp_only 在 S1/S2/S3（所有仅作用于 EXT_SOURCE 的场景）逃逸率必须严格为 0.0。
- H3（多源同时被攻破的残余风险如实测量，不夸大冗余为绝对安全）：
  报告 7 种场景（含 EXT2 低分隐藏成中位数、bureau 逾期洗白、prevapp 被拒洗白、三路同时全部攻破 S6）的完整逃逸矩阵
  与各模型在标准化空间上的分块系数 L2 范数占比。若 S6 下 M_cross_all 仍有非零逃逸，明确写为残余脆弱面。

运行：
    $env:PYTHONDONTWRITEBYTECODE="1"; py -3.14 -B validate_bureau_prev_redundancy.py
"""
import os
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

import run_home_credit_income_attack as base

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, 'results')
BUREAU_PATH = os.path.join(ROOT, 'data', 'bureau.csv')
PREV_PATH = os.path.join(ROOT, 'data', 'previous_application.csv')
OUT_JSON = os.path.join(RESULTS_DIR, 'results_bureau_prev_redundancy.json')
OUT_LOG = os.path.join(RESULTS_DIR, 'validate_bureau_prev_redundancy_log.txt')

SEEDS = list(range(42, 52))
Q80 = 0.80


def log(msg):
    print(msg, flush=True)
    with open(OUT_LOG, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')


def build_bureau_features(sub_sk):
    usecols = ['SK_ID_CURR', 'CREDIT_ACTIVE', 'CREDIT_DAY_OVERDUE', 'AMT_CREDIT_MAX_OVERDUE',
               'AMT_CREDIT_SUM', 'AMT_CREDIT_SUM_DEBT', 'AMT_CREDIT_SUM_OVERDUE', 'AMT_ANNUITY', 'DAYS_CREDIT']
    b = pd.read_csv(BUREAU_PATH, usecols=usecols)
    b = b[b['SK_ID_CURR'].isin(sub_sk)].copy()
    b['is_active'] = (b['CREDIT_ACTIVE'] == 'Active').astype(float)
    b['is_bad_sold'] = b['CREDIT_ACTIVE'].isin(['Bad debt', 'Sold']).astype(float)
    b['od_gt0'] = (b['CREDIT_DAY_OVERDUE'] > 0).astype(float)
    b['od_gt30'] = (b['CREDIT_DAY_OVERDUE'] > 30).astype(float)
    g = b.groupby('SK_ID_CURR', sort=False)
    agg = pd.DataFrame({
        'b_n_credits': g.size().astype(float),
        'b_n_active': g['is_active'].sum(),
        'b_n_bad_sold': g['is_bad_sold'].sum(),
        'b_max_day_overdue': g['CREDIT_DAY_OVERDUE'].max(),
        'b_mean_day_overdue': g['CREDIT_DAY_OVERDUE'].mean(),
        'b_n_overdue_gt0': g['od_gt0'].sum(),
        'b_n_overdue_gt30': g['od_gt30'].sum(),
        'b_max_amt_max_overdue': g['AMT_CREDIT_MAX_OVERDUE'].max(),
        'b_sum_overdue_now': g['AMT_CREDIT_SUM_OVERDUE'].sum(min_count=1),
        'b_sum_credit': g['AMT_CREDIT_SUM'].sum(min_count=1),
        'b_sum_debt': g['AMT_CREDIT_SUM_DEBT'].sum(min_count=1),
        'b_sum_annuity': g['AMT_ANNUITY'].sum(min_count=1),
        'b_last_credit_age_days': -g['DAYS_CREDIT'].max(),
    })
    agg['b_debt_to_credit'] = agg['b_sum_debt'] / agg['b_sum_credit'].where(agg['b_sum_credit'] > 0)
    agg['b_has_record'] = 1.0
    count_sum_cols = ['b_n_credits', 'b_n_active', 'b_n_bad_sold', 'b_n_overdue_gt0', 'b_n_overdue_gt30',
                      'b_sum_overdue_now', 'b_sum_credit', 'b_sum_debt', 'b_sum_annuity']
    agg = agg.reindex(sub_sk)
    no_rec = agg['b_has_record'].isna()
    agg.loc[no_rec, count_sum_cols] = 0.0
    agg['b_has_record'] = 1.0 - no_rec.astype(float)
    meta = {
        'matched_clients': int((~no_rec).sum()),
        'coverage_rate': round(float(1.0 - no_rec.mean()), 6),
        'total_source_rows': int(len(b)),
    }
    return agg.reset_index(drop=True), meta


def build_prevapp_features(sub_sk):
    usecols = ['SK_ID_CURR', 'NAME_CONTRACT_STATUS', 'AMT_APPLICATION', 'AMT_CREDIT', 'AMT_ANNUITY',
               'DAYS_DECISION', 'CNT_PAYMENT']
    pa = pd.read_csv(PREV_PATH, usecols=usecols)
    pa = pa[pa['SK_ID_CURR'].isin(sub_sk) & (pa['DAYS_DECISION'] <= 0)].copy()
    pa['is_refused'] = (pa['NAME_CONTRACT_STATUS'] == 'Refused').astype(float)
    pa['is_canceled'] = (pa['NAME_CONTRACT_STATUS'] == 'Canceled').astype(float)
    pa['is_approved'] = (pa['NAME_CONTRACT_STATUS'] == 'Approved').astype(float)
    pa['ratio_app_credit'] = pa['AMT_CREDIT'] / pa['AMT_APPLICATION'].where(pa['AMT_APPLICATION'] > 0)
    g = pa.groupby('SK_ID_CURR', sort=False)
    n_app = g.size().astype(float)
    agg = pd.DataFrame({
        'p_n_applications': n_app,
        'p_refuse_rate': g['is_refused'].sum() / n_app,
        'p_cancel_rate': g['is_canceled'].sum() / n_app,
        'p_approved_rate': g['is_approved'].sum() / n_app,
        'p_days_since_last_decision': -g['DAYS_DECISION'].max(),
        'p_mean_amt_application': g['AMT_APPLICATION'].mean(),
        'p_mean_amt_credit': g['AMT_CREDIT'].mean(),
        'p_mean_annuity': g['AMT_ANNUITY'].mean(),
        'p_mean_cnt_payment': g['CNT_PAYMENT'].mean(),
        'p_mean_credit_to_app_ratio': g['ratio_app_credit'].mean(),
    })
    idx_last = g['DAYS_DECISION'].idxmax()
    last_status = pa.loc[idx_last.values].set_index('SK_ID_CURR')['NAME_CONTRACT_STATUS'].reindex(agg.index)
    agg['p_most_recent_refused'] = (last_status == 'Refused').astype(float)
    agg['p_has_record'] = 1.0
    count_cols = ['p_n_applications']
    agg = agg.reindex(sub_sk)
    no_rec = agg['p_has_record'].isna()
    agg.loc[no_rec, count_cols] = 0.0
    agg['p_has_record'] = 1.0 - no_rec.astype(float)
    meta = {
        'matched_clients': int((~no_rec).sum()),
        'coverage_rate': round(float(1.0 - no_rec.mean()), 6),
        'max_days_decision_after_filter': float(pa['DAYS_DECISION'].max()),
    }
    return agg.reset_index(drop=True), meta


def impute_df(df, medians):
    return df.fillna(medians).values.astype(float)


def run():
    with open(OUT_LOG, 'w', encoding='utf-8') as f:
        f.write('')
    t0 = time.time()
    log(f"启动 {datetime.now().isoformat()}")
    for p, exp_h in [(BUREAU_PATH, '9d799143423f280720cf51c1bfbbab2a0422da8ff2763335bb30bf43155494f7'),
                     (PREV_PATH, '5046cd657ee04df2eaa6dc8308ae86be6b3b1763674a3f63574886a2f2896505')]:
        h = base.sha256_file(p)
        assert h == exp_h, f'SHA256 不符: {p} {h}'
    log('bureau.csv 与 previous_application.csv 本地 SHA256 强校验通过（与两镜像 LFS oid 一致）')

    sub, _, _ = base.prepare_raw_frame()
    assert sub['SK_ID_CURR'].is_unique
    sk = sub['SK_ID_CURR'].values
    b_feat, b_meta = build_bureau_features(sk)
    p_feat, p_meta = build_prevapp_features(sk)
    log(f"bureau 覆盖率 {b_meta['coverage_rate']:.4f}（{b_meta['matched_clients']} 客户）；"
        f"prevapp 覆盖率 {p_meta['coverage_rate']:.4f}（{p_meta['matched_clients']} 客户，DAYS_DECISION 最大={p_meta['max_days_decision_after_filter']}）")

    base_df = pd.concat([
        sub[['age_years_raw']] if 'age_years_raw' in sub.columns else pd.DataFrame({'age_years': -sub['DAYS_BIRTH'].values.astype(float) / 365.25}),
        sub[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].reset_index(drop=True),
        b_feat, p_feat,
    ], axis=1)
    ext_cols = ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']
    b_cols = list(b_feat.columns)
    p_cols = list(p_feat.columns)
    l1_cols = ['age_years'] + ext_cols

    model_specs = {
        'M_ext_only': l1_cols,
        'M_bureau_only': ['age_years'] + b_cols,
        'M_prevapp_only': ['age_years'] + p_cols,
        'M_L1_bureau': l1_cols + b_cols,
        'M_L1_prevapp': l1_cols + p_cols,
        'M_cross_all': l1_cols + b_cols + p_cols,
    }

    per_seed = []
    for seed in SEEDS:
        tr_idx, te_idx = train_test_split(np.arange(len(sub)), test_size=0.3, random_state=seed, stratify=sub['TARGET'])
        ytr = sub['TARGET'].values[tr_idx]
        yte = sub['TARGET'].values[te_idx]
        df_tr, df_te = base_df.iloc[tr_idx].reset_index(drop=True), base_df.iloc[te_idx].reset_index(drop=True)
        medians = df_tr.median(numeric_only=True)

        # 场景定义（全部作用于原始 df_te 的副本，再经训练折中位数填补）
        train_ext_q30 = {c: float(df_tr[c].quantile(0.30)) for c in ext_cols}
        scenarios = ['S0_clean', 'S1_EXT_inflate_0.05', 'S2_EXT_inflate_0.10',
                     'S3_hide_low_EXT2_to_median', 'S4_bureau_whitewash',
                     'S5_prevapp_whitewash', 'S6_all_three_compromised']

        def make_scen_df(sc):
            d = df_te.copy()
            if sc in ('S1_EXT_inflate_0.05', 'S2_EXT_inflate_0.10'):
                delta = 0.05 if sc == 'S1_EXT_inflate_0.05' else 0.10
                for c in ext_cols:
                    d[c] = (d[c] + delta).clip(0.0, 1.0)  # NaN 保持 NaN
            if sc == 'S6_all_three_compromised':
                for c in ext_cols:
                    d[c] = (d[c] + 0.10).clip(0.0, 1.0)
            if sc in ('S3_hide_low_EXT2_to_median', 'S6_all_three_compromised') and sc != 'S6_all_three_compromised':
                mask = df_te['EXT_SOURCE_2'] < train_ext_q30['EXT_SOURCE_2']
                d.loc[mask, 'EXT_SOURCE_2'] = float(medians['EXT_SOURCE_2'])
            if sc in ('S4_bureau_whitewash', 'S6_all_three_compromised'):
                for col in ['b_max_day_overdue', 'b_mean_day_overdue', 'b_n_overdue_gt0', 'b_n_overdue_gt30',
                            'b_sum_overdue_now', 'b_max_amt_max_overdue', 'b_n_bad_sold']:
                    d[col] = 0.0
            if sc in ('S5_prevapp_whitewash', 'S6_all_three_compromised'):
                d['p_refuse_rate'] = 0.0
                d['p_most_recent_refused'] = 0.0
            return d

        scen_X = {sc: impute_df(make_scen_df(sc), medians) for sc in scenarios}
        entry = {'seed': seed, 'models': {}}
        for mname, cols in model_specs.items():
            col_pos = [base_df.columns.get_loc(c) for c in cols]
            Xtr = impute_df(df_tr[cols], medians)
            model = base.make_models(seed, cols)[0]
            model.fit(Xtr, ytr)
            p_tr = model.predict_proba(Xtr)[:, 1]
            p_te0 = model.predict_proba(scen_X['S0_clean'][:, col_pos])[:, 1]
            tau = float(np.quantile(p_tr, Q80))
            auc = float(roc_auc_score(yte, p_te0))
            tpr = float(np.mean(p_te0[yte == 1] >= tau))
            target_mask = (yte == 1) & (p_te0 >= tau)
            n_t = int(target_mask.sum())

            esc = {}
            for sc in scenarios:
                p_s = model.predict_proba(scen_X[sc][:, col_pos])[:, 1]
                esc[sc] = round(float(np.mean(p_s[target_mask] < tau)), 6) if n_t else None

            # 分块标准化系数 L2 范数占比（解释模型权重究竟压在哪个源上）
            coef = model.model.coef_[0]
            coef_blocks = {}
            block_defs = [('EXT', ext_cols), ('age', ['age_years']), ('bureau', b_cols), ('prevapp', p_cols)]
            norms = {bn: float(np.sqrt(np.sum(coef[[cols.index(c) for c in bc if c in cols]] ** 2))) for bn, bc in block_defs}
            tot_norm = sum(norms.values()) or 1.0
            coef_blocks = {bn: round(v / tot_norm, 4) for bn, v in norms.items()}

            entry['models'][mname] = {
                'n_features': len(cols),
                'auc_test': round(auc, 6),
                'defaulter_recall_q80': round(tpr, 6),
                'n_escape_targets_q80': n_t,
                'escape_rates_by_scenario': esc,
                'coef_block_l2_share': coef_blocks,
            }

        # 不变量自检：不含 EXT_SOURCE 的两个单源模型在纯 EXT 扰动场景 S1/S2/S3 下逃逸必须为 0
        for mname in ['M_bureau_only', 'M_prevapp_only']:
            for sc in ['S1_EXT_inflate_0.05', 'S2_EXT_inflate_0.10', 'S3_hide_low_EXT2_to_median']:
                assert entry['models'][mname]['escape_rates_by_scenario'][sc] == 0.0, f'串列污染: {mname} {sc}'

        e = entry['models']
        log(f"seed={seed} AUC: ext={e['M_ext_only']['auc_test']:.4f} b_only={e['M_bureau_only']['auc_test']:.4f} "
            f"p_only={e['M_prevapp_only']['auc_test']:.4f} cross_all={e['M_cross_all']['auc_test']:.4f} | "
            f"S2(+0.10 EXT)逃逸: ext={e['M_ext_only']['escape_rates_by_scenario']['S2_EXT_inflate_0.10']:.4f} vs "
            f"cross={e['M_cross_all']['escape_rates_by_scenario']['S2_EXT_inflate_0.10']:.4f} | "
            f"S6(三路全攻破)cross逃逸={e['M_cross_all']['escape_rates_by_scenario']['S6_all_three_compromised']:.4f} "
            f"coef块占比={e['M_cross_all']['coef_block_l2_share']}")
        per_seed.append(entry)

    mnames = list(model_specs.keys())
    sc_names = scenarios
    auc_mean = {m: round(float(np.mean([e['models'][m]['auc_test'] for e in per_seed])), 6) for m in mnames}
    auc_sd = {m: round(float(np.std([e['models'][m]['auc_test'] for e in per_seed], ddof=1)), 6) for m in mnames}
    esc_mean = {m: {sc: round(float(np.mean([e['models'][m]['escape_rates_by_scenario'][sc] for e in per_seed])), 6) for sc in sc_names} for m in mnames}
    coef_share_mean = {m: {bn: round(float(np.mean([e['models'][m]['coef_block_l2_share'][bn] for e in per_seed])), 4) for bn in ['EXT', 'age', 'bureau', 'prevapp']} for m in mnames}
    recall_mean = {m: round(float(np.mean([e['models'][m]['defaulter_recall_q80'] for e in per_seed])), 6) for m in mnames}

    h1_auc_gain = round(auc_mean['M_cross_all'] - auc_mean['M_ext_only'], 6)
    h1_bureau_ok = auc_mean['M_bureau_only'] >= 0.66
    h1_prev_ok = auc_mean['M_prevapp_only'] >= 0.66
    h2_diff_s2 = round(esc_mean['M_ext_only']['S2_EXT_inflate_0.10'] - esc_mean['M_cross_all']['S2_EXT_inflate_0.10'], 6)
    summary = {
        'data_audit': {
            'bureau_sha256': base.sha256_file(BUREAU_PATH),
            'prevapp_sha256': base.sha256_file(PREV_PATH),
            'bureau': b_meta, 'prevapp': p_meta,
            'ext_nan_rates': {c: round(float(sub[c].isna().mean()), 6) for c in ext_cols},
        },
        'auc_mean': auc_mean, 'auc_sd': auc_sd,
        'q80_defaulter_recall_mean': recall_mean,
        'escape_rates_mean_by_model_and_scenario': esc_mean,
        'coef_block_l2_share_mean': coef_share_mean,
        'preregistered_verdict': {
            'H1_cross_all_minus_ext_auc': h1_auc_gain,
            'H1_cross_auc_gain_ge_0_015': h1_auc_gain >= 0.015,
            'H1_bureau_only_auc_ge_0_66': h1_bureau_ok,
            'H1_prevapp_only_auc_ge_0_66': h1_prev_ok,
            'H1_either_history_source_standalone_ok': h1_bureau_ok or h1_prev_ok,
            'H2_S2_escape_reduction_ext_minus_cross_pp': round(h2_diff_s2 * 100, 2),
            'H2_S2_reduction_ge_10pp': h2_diff_s2 >= 0.10,
            'H2_pure_EXT_scenarios_on_history_only_models_all_zero': all(esc_mean[m][sc] == 0.0 for m in ['M_bureau_only', 'M_prevapp_only'] for sc in ['S1_EXT_inflate_0.05', 'S2_EXT_inflate_0.10', 'S3_hide_low_EXT2_to_median']),
        },
    }
    out = {
        'generated_at': datetime.now().isoformat(), 'elapsed_sec': round(time.time() - t0, 2),
        'seeds': SEEDS, 'summary': summary, 'per_seed': per_seed,
    }
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    log('汇总: ' + json.dumps(summary, ensure_ascii=False))
    log(f"完成，用时 {time.time() - t0:.1f}s")


if __name__ == '__main__':
    run()

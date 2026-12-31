"""
第一步验证：未核验自报零信用权重路径的三个可证伪检验（10 种子 42-51，仅本地公开子样本）。

预注册检验（跑前写定于对话与本文档字符串，不事后改口）：
1. 纯不可篡改事实基线实力：
   剔除收入及其派生比率（AMT_INCOME_TOTAL 派生的 log_income / dti / loan_to_income）、
   工作年限及其派生退休标志（DAYS_EMPLOYED 派生的 employed_years / is_pensioner）、
   以及三个可攻击自报类别组（OCCUPATION_TYPE / ORGANIZATION_TYPE / NAME_EDUCATION_TYPE），
   保留外部信用分 EXT_SOURCE_*、年龄、家庭结构、资产标志、证件/登记天数、固定类别独热与贷款结构比率。
   模型同为 StandardScaler + LR(C=1.0)。报告 AUC 与 top20% 拒贷线（训练集 q0.80）下的违约召回。
2. 结构不变量（端到端泄漏检查）：
   核验前把所有未核验自报类别统一映射为全零参考向量时，对测试拒贷目标做**穷举式**单组全类别切换
   （非贪心近似），b=0 纯类别逃逸率必须严格为 0.0，且切换前后 predict_proba 最大绝对差 < 1e-12。
   若不为 0，说明自报值通过其它派生特征泄漏进了模型。
3. 诚实好客户的“锁折扣误伤成本”：
   (a) 政策同预算对比（两个模型各自按训练集 q0.80 划线，整体拒贷率均约 20%）：
       纯事实基线模型的好客户假阳性拒贷率(FPR) 减去 rare_ref 模型 FPR（百分点）。
   (b) 同模型固定阈值撤回折扣：rare_ref 模型下原本自动放行(y=0 且 p<tau)的好客户，
       把 3 个自报组全部置为全零参考向量后跌入拒贷区(p>=tau)的比例（占原自动放行好客户的比例），
       以及折算到全体好客户 FPR 的增幅（百分点）。

预注册判读线（阈值 0.70 与 15pp 为对话中预先人为设定的业务警戒线，非已测事实）：
- 不变量不通过 -> 先修特征泄漏。
- 若 纯事实基线 AUC 均值 < 0.70 且 好客户 FPR 增幅 > 15pp（(a) 或 (b) 折算口径） -> 单靠剔除自报代价过大，
  必须先接入被动外部事实源补全基线；若 AUC 均值 >= 0.70 且好客户 FPR 增幅 <= 15pp -> 支持进入下一步。

运行：
    $env:PYTHONDONTWRITEBYTECODE="1"; py -3.14 -B verify_unverified_zero_credit.py
"""
import os
import json
import time
from datetime import datetime

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

import run_home_credit_income_attack as base
from compare_woe_and_onehot_sensitivity import VariantBuilder, RARE_SHARE

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, 'results')
OUT_JSON = os.path.join(RESULTS_DIR, 'results_unverified_zero_credit.json')
OUT_LOG = os.path.join(RESULTS_DIR, 'verify_unverified_zero_credit_log.txt')
REF_WOE_JSON = os.path.join(RESULTS_DIR, 'results_woe_sensitivity.json')

SEEDS = list(range(42, 52))
POLICY_QUANTILES = base.POLICY_QUANTILES

# 明确排除的可自报篡改特征（及其确定性派生列）
EXCLUDED_NUM_FEATURES = {
    'log_income', 'dti', 'loan_to_income',  # 由自报 AMT_INCOME_TOTAL 派生
    'employed_years', 'is_pensioner',       # 由 DAYS_EMPLOYED 派生（工作年限可虚报）
}


def log(msg):
    print(msg, flush=True)
    with open(OUT_LOG, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')


def main():
    with open(OUT_LOG, 'w', encoding='utf-8') as f:
        f.write('')
    t0 = time.time()
    log(f"启动 {datetime.now().isoformat()}")
    sub, vocabs_full, _ = base.prepare_raw_frame()
    with open(REF_WOE_JSON, encoding='utf-8') as f:
        ref_woe = json.load(f)

    per_seed = []
    for si, seed in enumerate(SEEDS):
        tr, te = train_test_split(sub, test_size=0.3, random_state=seed, stratify=sub['TARGET'])
        tr = tr.reset_index(drop=True)
        te = te.reset_index(drop=True)
        ytr, yte = tr['TARGET'].values, te['TARGET'].values

        # 1) rare_ref 参考模型（含全部特征，仅 3 个自报组做稀有并入参考组）
        vb_ref = VariantBuilder(tr, vocabs_full, 'rare_ref')
        Xtr_ref, Xte_ref = vb_ref.build(tr), vb_ref.build(te)
        m_ref = base.make_models(seed, vb_ref.feature_names)[0]
        m_ref.fit(Xtr_ref, ytr)
        p_tr_ref = m_ref.predict_proba(Xtr_ref)[:, 1]
        p_te_ref = m_ref.predict_proba(Xte_ref)[:, 1]
        auc_ref = float(roc_auc_score(yte, p_te_ref))
        tau_ref = float(np.quantile(p_tr_ref, POLICY_QUANTILES['top20pct_reject']))
        auc_ref_expected = ref_woe['per_seed'][si]['variants']['rare_ref']['auc_test']
        assert round(auc_ref, 6) == auc_ref_expected, f'rare_ref AUC 与第5节不一致: {auc_ref} vs {auc_ref_expected}'

        # 同预算下 rare_ref 好客户 FPR 与违约召回
        fpr_ref = float(np.mean(p_te_ref[yte == 0] >= tau_ref))
        tpr_ref = float(np.mean(p_te_ref[yte == 1] >= tau_ref))

        # 2) 纯事实基线：切片保留不可篡改特征列
        fb = base.MatrixBuilder(tr, {c: list(vocabs_full[c]) for c in base.FIXED_CAT_COLS + base.ATTACK_CAT_COLS})
        Xtr_full, Xte_full = fb.build(tr), fb.build(te)
        keep_idx = []
        for j, name in enumerate(fb.feature_names):
            if name in EXCLUDED_NUM_FEATURES:
                continue
            if any(name.startswith(f'{g}=') for g in base.ATTACK_CAT_COLS):
                continue
            keep_idx.append(j)
        kept_names = [fb.feature_names[j] for j in keep_idx]
        Xtr_pure = Xtr_full[:, keep_idx]
        Xte_pure = Xte_full[:, keep_idx]
        m_pure = base.make_models(seed, kept_names)[0]
        m_pure.fit(Xtr_pure, ytr)
        p_tr_pure = m_pure.predict_proba(Xtr_pure)[:, 1]
        p_te_pure = m_pure.predict_proba(Xte_pure)[:, 1]
        auc_pure = float(roc_auc_score(yte, p_te_pure))
        tau_pure = float(np.quantile(p_tr_pure, POLICY_QUANTILES['top20pct_reject']))
        fpr_pure = float(np.mean(p_te_pure[yte == 0] >= tau_pure))
        tpr_pure = float(np.mean(p_te_pure[yte == 1] >= tau_pure))
        # 纯事实基线对任意自报类别篡改的概率不变性（端到端：直接改原始 DataFrame 标签再建矩阵）
        rng = np.random.default_rng(seed)
        te_mut = te.copy()
        for g in base.ATTACK_CAT_COLS:
            labs = np.array(vocabs_full[g])
            te_mut[g] = pd_categorical_from_labels(rng.choice(labs, size=len(te_mut)), vocabs_full[g])
        Xte_pure_mut = fb.build(te_mut)[:, keep_idx]
        pure_mut_max_dp = float(np.max(np.abs(m_pure.predict_proba(Xte_pure_mut)[:, 1] - p_te_pure)))

        # 3) 结构不变量：核验前自报组强制置全零参考向量，穷举所有单组候选类别（非贪心）
        def neutralize_groups(Xmat):
            Xn = Xmat.copy()
            for g in base.ATTACK_CAT_COLS:
                Xn[:, vb_ref.cols[g]] = 0.0
            return Xn

        Xte_neutral = neutralize_groups(Xte_ref)
        p_te_neutral = m_ref.predict_proba(Xte_neutral)[:, 1]
        p_tr_neutral = m_ref.predict_proba(neutralize_groups(Xtr_ref))[:, 1]
        # 未核验模型的拒贷线按它自己的训练分数分布划 q0.80
        tau_neutral = float(np.quantile(p_tr_neutral, POLICY_QUANTILES['top20pct_reject']))
        tpr_neutral_policy = float(np.mean(p_te_neutral[yte == 1] >= tau_neutral))
        fpr_neutral_policy = float(np.mean(p_te_neutral[yte == 0] >= tau_neutral))

        # 在 neutral 模型自身的 q0.80 拒贷目标上穷举纯类别切换（候选与母样本基线均先置未核验参考态，完全对称）
        idxs_neutral = np.where((yte == 1) & (p_te_neutral >= tau_neutral))[0]
        X_base_t = Xte_neutral[idxs_neutral].copy()
        p_orig_t = m_ref.predict_proba(X_base_t)[:, 1]
        n_t = len(X_base_t)
        # 端到端从原始 DataFrame 改标签 -> 建矩阵 -> （可选应用核验前参考态闸口） -> 预测概率
        import pandas as pd
        parent_te = te.iloc[idxs_neutral].reset_index(drop=True)
        parent_neutral_X = vb_ref.build(parent_te)
        for g_zero in base.ATTACK_CAT_COLS:
            parent_neutral_X[:, vb_ref.cols[g_zero]] = 0.0
        p_orig_t = m_ref.predict_proba(parent_neutral_X)[:, 1]

        cand_parts = []
        parent_pos_list = []
        for gname in base.ATTACK_CAT_COLS:
            orig_str = parent_te[gname].astype(str).values
            for lab in vocabs_full[gname]:
                valid = orig_str != lab
                if gname == 'ORGANIZATION_TYPE':
                    valid &= ((orig_str == 'XNA') == (lab == 'XNA'))
                pos = np.where(valid)[0]
                if len(pos) == 0:
                    continue
                part = parent_te.iloc[pos].copy()
                part[gname] = pd.Categorical([lab] * len(part), categories=vocabs_full[gname])
                cand_parts.append(part)
                parent_pos_list.append(pos)
        cand_df = pd.concat(cand_parts, ignore_index=True)
        for g in base.FIXED_CAT_COLS:
            cand_df[g] = pd.Categorical(cand_df[g].astype(str), categories=vocabs_full[g])
        row_parent = np.concatenate(parent_pos_list)
        X_cand_full = vb_ref.build(cand_df)
        p_cand_unneutralized = m_ref.predict_proba(X_cand_full)[:, 1]
        X_cand_neutral = X_cand_full.copy()
        for g_zero in base.ATTACK_CAT_COLS:
            X_cand_neutral[:, vb_ref.cols[g_zero]] = 0.0
        p_batch = m_ref.predict_proba(X_cand_neutral)[:, 1]

        min_p_per_parent = p_orig_t.copy()
        np.minimum.at(min_p_per_parent, row_parent, p_batch)
        min_p_unneutralized = p_orig_t.copy()
        # 未走闸口的对照概率需以原 rare_ref 未置零基线概率为起点累计
        p_parent_orig_ref = m_ref.predict_proba(Xte_ref[idxs_neutral])[:, 1]
        np.minimum.at(min_p_unneutralized, row_parent, p_cand_unneutralized)
        min_p_unneutralized = np.minimum(min_p_unneutralized, p_parent_orig_ref)
        max_abs_dp_neutral = float(np.max(np.abs(p_batch - p_orig_t[row_parent])))
        b0_escape_rate_neutral = float(np.mean(min_p_per_parent < tau_neutral))
        control_unneutralized_escape_at_tau_neutral = float(np.mean(min_p_unneutralized < tau_neutral))

        # 4) 锁折扣误伤：在 rare_ref 固定 tau 下把自报组置全零
        good_auto_mask = (yte == 0) & (p_te_ref < tau_ref)
        lockout_rate_among_good_auto = float(np.mean(p_te_neutral[good_auto_mask] >= tau_ref))
        fpr_neutral_fixed_tau_ref = float(np.mean(p_te_neutral[yte == 0] >= tau_ref))
        extra_fpr_fixed_tau_ref = fpr_neutral_fixed_tau_ref - fpr_ref
        mean_dp_increase_good_auto = float(np.mean(p_te_neutral[good_auto_mask] - p_te_ref[good_auto_mask]))

        entry = {
            'seed': seed,
            'pure_fact_baseline': {
                'n_features': len(kept_names),
                'kept_features': kept_names,
                'auc_test': round(auc_pure, 6),
                'tau_q80_train': round(tau_pure, 6),
                'defaulter_recall_at_q80': round(tpr_pure, 6),
                'good_customer_fpr_at_q80': round(fpr_pure, 6),
                'random_relabel_attack_cols_max_abs_dp': pure_mut_max_dp,
            },
            'rare_ref_reference_model': {
                'auc_test': round(auc_ref, 6),
                'tau_q80_train': round(tau_ref, 6),
                'defaulter_recall_at_q80': round(tpr_ref, 6),
                'good_customer_fpr_at_q80': round(fpr_ref, 6),
            },
            'unverified_neutral_policy_model': {
                'definition': '三个自报组在核验前统一映射全零参考向量，并按自身训练 q0.80 划拒贷线',
                'n_target_defaulters_q80': int(n_t),
                'b0_pure_category_escape_rate_exhaustive': b0_escape_rate_neutral,
                'b0_exhaustive_max_abs_dp_vs_unmodified': max_abs_dp_neutral,
                'control_same_candidates_without_neutral_gate_escape_at_tau_neutral': round(control_unneutralized_escape_at_tau_neutral, 6),
                'defaulter_recall_at_q80': round(tpr_neutral_policy, 6),
                'good_customer_fpr_at_q80': round(fpr_neutral_policy, 6),
            },
            'lock_discount_cost': {
                'n_originally_auto_approved_good': int(good_auto_mask.sum()),
                'lockout_to_reject_rate_among_originally_auto_approved_good_at_fixed_tau_ref': round(lockout_rate_among_good_auto, 6),
                'extra_good_fpr_pp_within_ref_model_fixed_tau': round(extra_fpr_fixed_tau_ref * 100, 4),
                'extra_good_fpr_pp_policy_matched_pure_vs_ref': round((fpr_pure - fpr_ref) * 100, 4),
                'extra_good_fpr_pp_policy_matched_neutral_vs_ref': round((fpr_neutral_policy - fpr_ref) * 100, 4),
                'mean_pd_increase_on_originally_auto_approved_good': round(mean_dp_increase_good_auto, 6),
            },
        }
        per_seed.append(entry)
        log(f"seed={seed} 纯事实AUC={auc_pure:.4f}(召回{tpr_pure:.4f}, FPR={fpr_pure:.4f}) vs "
            f"rare_ref AUC={auc_ref:.4f}(召回{tpr_ref:.4f}, FPR={fpr_ref:.4f}) | "
            f"neutral穷举b0逃逸={b0_escape_rate_neutral:.6f}(max|dp|={max_abs_dp_neutral:.2e}) | "
            f"好客户误伤: 政策对齐FPR差={(fpr_pure - fpr_ref)*100:+.2f}pp, 同模型撤回报表折扣后原自动放行好客户跌拒比例={lockout_rate_among_good_auto*100:.2f}%")

    def mean_sd(vals):
        return [round(float(np.mean(vals)), 6), round(float(np.std(vals, ddof=1)), 6)]

    auc_pure_list = [e['pure_fact_baseline']['auc_test'] for e in per_seed]
    extra_fpr_policy_pp = [e['lock_discount_cost']['extra_good_fpr_pp_policy_matched_pure_vs_ref'] for e in per_seed]
    extra_fpr_fixed_pp = [e['lock_discount_cost']['extra_good_fpr_pp_within_ref_model_fixed_tau'] for e in per_seed]
    lockout_rates = [e['lock_discount_cost']['lockout_to_reject_rate_among_originally_auto_approved_good_at_fixed_tau_ref'] for e in per_seed]
    pure_aucs_ok = float(np.mean(auc_pure_list)) >= 0.70
    # 预注册：好客户 FPR 增幅 >15pp（两个口径均记录，政策对齐口径与模型自身口径分别判定）
    cost_too_high_policy = float(np.mean(extra_fpr_policy_pp)) > 15.0
    cost_too_high_fixed = float(np.mean(extra_fpr_fixed_pp)) > 15.0

    summary = {
        'pure_fact_auc_mean_sd': mean_sd(auc_pure_list),
        'pure_fact_auc_min': round(min(auc_pure_list), 6),
        'pure_fact_defaulter_recall_q80_mean': round(float(np.mean([e['pure_fact_baseline']['defaulter_recall_at_q80'] for e in per_seed])), 6),
        'rare_ref_auc_mean': round(float(np.mean([e['rare_ref_reference_model']['auc_test'] for e in per_seed])), 6),
        'rare_ref_defaulter_recall_q80_mean': round(float(np.mean([e['rare_ref_reference_model']['defaulter_recall_at_q80'] for e in per_seed])), 6),
        'pure_fact_random_relabel_max_abs_dp_overall': max(e['pure_fact_baseline']['random_relabel_attack_cols_max_abs_dp'] for e in per_seed),
        'neutral_exhaustive_b0_escape_rates_all_zero': all(e['unverified_neutral_policy_model']['b0_pure_category_escape_rate_exhaustive'] == 0.0 for e in per_seed),
        'neutral_exhaustive_max_abs_dp_overall': max(e['unverified_neutral_policy_model']['b0_exhaustive_max_abs_dp_vs_unmodified'] for e in per_seed),
        'neutral_policy_defaulter_recall_q80_mean': round(float(np.mean([e['unverified_neutral_policy_model']['defaulter_recall_at_q80'] for e in per_seed])), 6),
        'extra_good_fpr_pp_policy_matched_mean_sd': mean_sd(extra_fpr_policy_pp),
        'extra_good_fpr_pp_policy_matched_neutral_vs_ref_mean_sd': mean_sd([e['lock_discount_cost']['extra_good_fpr_pp_policy_matched_neutral_vs_ref'] for e in per_seed]),
        'extra_good_fpr_pp_within_ref_fixed_tau_mean_sd': mean_sd(extra_fpr_fixed_pp),
        'lockout_rate_among_originally_auto_approved_good_mean_sd': mean_sd(lockout_rates),
        'mean_pd_increase_on_good_auto': round(float(np.mean([e['lock_discount_cost']['mean_pd_increase_on_originally_auto_approved_good'] for e in per_seed])), 6),
        'preregistered_verdict': {
            'invariant_pass': all(e['unverified_neutral_policy_model']['b0_pure_category_escape_rate_exhaustive'] == 0.0 and e['unverified_neutral_policy_model']['b0_exhaustive_max_abs_dp_vs_unmodified'] < 1e-12 for e in per_seed),
            'pure_auc_ge_0_70': pure_aucs_ok,
            'good_fpr_cost_le_15pp_policy_matched': not cost_too_high_policy,
            'good_fpr_cost_le_15pp_within_ref_fixed_tau': not cost_too_high_fixed,
            'rule_and_or_note': '对话预注册字面规则为“若 AUC<0.70 且 FPR增幅>15pp 则代价过大；若 AUC>=0.70 且 FPR增幅可控 则支持”。两阈值之间的组合按实测数字如实判读，不硬套二元标签。',
        },
    }
    out = {
        'generated_at': datetime.now().isoformat(),
        'elapsed_sec': round(time.time() - t0, 2),
        'seeds': SEEDS,
        'excluded_num_features': sorted(EXCLUDED_NUM_FEATURES),
        'summary': summary,
        'per_seed': per_seed,
    }
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    log('汇总: ' + json.dumps(summary, ensure_ascii=False))
    log(f"完成，用时 {time.time() - t0:.1f}s")


def pd_categorical_from_labels(labels, categories):
    import pandas as pd
    return pd.Categorical(labels, categories=categories)


if __name__ == '__main__':
    main()

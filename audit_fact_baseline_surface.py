"""
豁免字段攻击面审计：检验第 6 节“纯事实基线”的 0.7293 AUC 与零逃逸是否靠未攻击的自报豁免撑住。

背景：第 6 节剔除收入/年限/3 组自报类别后保留了 26 个特征，但“不在攻击白名单”不等于现实中不可篡改。
本脚本将这 26 个特征按现实来源做无遗漏互斥划分（脚本内断言恰好覆盖 26 列）：
- L1     : 外部征信分与年龄 EXT_SOURCE_1/2/3、age_years（4 列）
- L_reg  : 登记/证件更新时间 DAYS_REGISTRATION、DAYS_ID_PUBLISH（2 列）
- L2     : 契约条款派生比率 annuity_to_credit、credit_to_goods（2 列）
- L3     : 此前豁免的表单自声明项：CNT_CHILDREN、CNT_FAM_MEMBERS、FLAG_OWN_CAR、FLAG_OWN_REALTY，
           以及 NAME_FAMILY_STATUS、NAME_HOUSING_TYPE、CODE_GENDER 的独热列（其余全部，共 18 列）。

模型统一 StandardScaler + LogisticRegression(C=1.0)，10 种子 42-51。
实验 1（剥离归因）：分别测 L1_only、L1+L_reg、L1+L_reg+L2（剔除 L3）、full26 的测试 AUC 与 q80 违约召回。
实验 2（豁免字段联合黑盒攻击）：对 full26 基线放开 L2+L3 攻击白名单：
- L2 数值：annuity_to_credit 与 credit_to_goods 在各自相对变化区间 [1-b, 1+b] 内 7x7=49 点网格；
- L3 原子修改（每步最多改 1 个 L3 字段，保证组内自洽）：
  (i) NAME_FAMILY_STATUS / NAME_HOUSING_TYPE / CODE_GENDER 单组独热切换；
  (ii) FLAG_OWN_CAR / FLAG_OWN_REALTY 单标志翻转；
  (iii) CNT_CHILDREN 在 {0..5} 或 CNT_FAM_MEMBERS 在 {1..6} 单字段调整，且强制 家庭成员数 >= 子女数 + 1。
搜索与主实验同为“L2 数值网格最优解与原数值起点”两起点叠加 L3 单字段原子修改的贪心策略，预算 b∈{0,0.1,0.25,0.5}
（累计 min_p 保证 0.00/0.50 口径单调），结果视为攻击能力下界。同时对 L1_only 模型做相同攻击验证零逃逸不变量。

预注册判读线（跑前定死，不事后改）：
- 若 full26 在 L2+L3 攻击下 b=0 逃逸率 > 30%，或 L3 剔除前后的 AUC 增量 (AUC_full26 - AUC_无L3) 均值 > 0.015，
  说明第 6 节零逃逸/高 AUC 相当程度靠未攻击豁免字段支撑。
- 若 L1_only AUC >= 0.70 且其 q80 违约召回与 full26 相差 <= 2pp，说明外部征信分+年龄足以替代软声明；
  若 L1_only AUC < 0.68，说明外部征信+年龄单源不足以支撑。

运行：
    $env:PYTHONDONTWRITEBYTECODE="1"; py -3.14 -B audit_fact_baseline_surface.py
"""
import os
import json
import time
from collections import Counter
from datetime import datetime

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

import run_home_credit_income_attack as base
from verify_unverified_zero_credit import EXCLUDED_NUM_FEATURES

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, 'results')
OUT_JSON = os.path.join(RESULTS_DIR, 'results_fact_baseline_surface.json')
OUT_LOG = os.path.join(RESULTS_DIR, 'audit_fact_baseline_surface_log.txt')
REF_S6_JSON = os.path.join(RESULTS_DIR, 'results_unverified_zero_credit.json')

SEEDS = list(range(42, 52))
BUDGETS = [0.0, 0.10, 0.25, 0.50]
POLICY_QUANTILES = base.POLICY_QUANTILES


def log(msg):
    print(msg, flush=True)
    with open(OUT_LOG, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')


def build_l3_deltas(xb, fb):
    """xb: (n, D_full) 原始特征矩阵。返回 (n, max_k, D_full) 的 L3 原子修改 delta 与标签列表。"""
    n, D = xb.shape
    cat_groups = ['NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'CODE_GENDER']
    per_row = []
    max_k = 0
    for i in range(n):
        items = []
        row = xb[i]
        for g in cat_groups:
            cols = fb.groups[g]
            onehot = row[cols]
            orig_pos = int(np.argmax(onehot))
            for pos, col in enumerate(cols):
                if pos == orig_pos:
                    continue
                v = np.zeros(D)
                v[cols] = -onehot
                v[col] = 1.0
                items.append((f'{g}->{fb.vocabs[g][pos]}', v))
        for name in ['FLAG_OWN_CAR', 'FLAG_OWN_REALTY']:
            col = fb.idx[name]
            v = np.zeros(D)
            v[col] = (1.0 - row[col]) - row[col]
            items.append((f'{name}->flip', v))
        c_child = fb.idx['CNT_CHILDREN']
        c_fam = fb.idx['CNT_FAM_MEMBERS']
        cur_child, cur_fam = int(round(row[c_child])), int(round(row[c_fam]))
        for val in range(0, 6):
            if val != cur_child and cur_fam >= val + 1:
                v = np.zeros(D)
                v[c_child] = float(val) - row[c_child]
                items.append((f'CNT_CHILDREN->{val}', v))
        for val in range(1, 7):
            if val != cur_fam and val >= cur_child + 1:
                v = np.zeros(D)
                v[c_fam] = float(val) - row[c_fam]
                items.append((f'CNT_FAM_MEMBERS->{val}', v))
        per_row.append(items)
        max_k = max(max_k, len(items))
    delta_mat = np.zeros((n, max_k, D))
    valid = np.zeros((n, max_k), dtype=bool)
    labels = np.full((n, max_k), '__pad__', dtype=object)
    for i, items in enumerate(per_row):
        if items:
            delta_mat[i, :len(items)] = np.array([t[1] for t in items])
            valid[i, :len(items)] = True
            for j, t in enumerate(items):
                labels[i, j] = t[0]
    return delta_mat, valid, labels


def attack_surface(model, fb, X_base_full, idxs, target_pol_mask, taus, exclude_exact_labels=None):
    n_t, D = X_base_full.shape
    l3_delta, l3_valid, l3_labels = build_l3_deltas(X_base_full, fb)
    if exclude_exact_labels:
        excl = set(exclude_exact_labels)
        for i in range(n_t):
            for j in range(l3_labels.shape[1]):
                if l3_valid[i, j] and l3_labels[i, j] in excl:
                    l3_valid[i, j] = False
                    l3_labels[i, j] = '__excluded__'
    max_k = l3_delta.shape[2 - 1]
    c_atc = fb.idx['annuity_to_credit']
    c_ctg = fb.idx['credit_to_goods']

    state = {'L2_only': {'min_p': model.predict_proba(X_base_full)[:, 1].copy()},
             'L2_plus_L3': {'min_p': model.predict_proba(X_base_full)[:, 1].copy(), 'src': np.full(n_t, '__orig__', dtype=object)}}
    snaps = {k: {} for k in state}

    def absorb(st, sl, p_c, meta=None):
        mp_old = st['min_p'][sl]
        upd = p_c < mp_old
        st['min_p'][sl] = np.minimum(mp_old, p_c)
        if meta is not None:
            cc = st['src'][sl].copy()
            cc[upd] = meta[upd]
            st['src'][sl] = cc

    for b in BUDGETS:
        factors = np.linspace(1.0 - b, 1.0 + b, 7)
        for s0 in range(0, n_t, 32):
            s1 = min(n_t, s0 + 32)
            sl = slice(s0, s1)
            xb = X_base_full[sl]
            bs = s1 - s0
            rows = np.arange(bs)
            K = len(factors)
            K2 = K * K
            XB = np.repeat(xb[:, None, :], K2, axis=1)
            m1 = np.repeat(factors, K)
            m2 = np.tile(factors, K)
            XB[:, :, c_atc] = xb[:, c_atc][:, None] * m1[None, :]
            XB[:, :, c_ctg] = xb[:, c_ctg][:, None] * m2[None, :]
            pL2 = model.predict_proba(XB.reshape(-1, D))[:, 1].reshape(bs, K2)
            best_l2 = np.argmin(pL2, axis=1)
            best_l2_x = XB[rows, best_l2]
            absorb(state['L2_only'], sl, pL2[rows, best_l2])

            starts = np.stack([best_l2_x, xb], axis=1)
            XC = starts[:, :, None, :] + l3_delta[sl][:, None, :, :]
            pC = model.predict_proba(XC.reshape(-1, D))[:, 1].reshape(bs, 2 * max_k)
            valid2 = np.concatenate([l3_valid[sl], l3_valid[sl]], axis=1)
            pC = np.where(valid2, pC, np.inf)
            bestC = np.argmin(pC, axis=1)
            labs2 = np.concatenate([l3_labels[sl], l3_labels[sl]], axis=1)
            absorb(state['L2_plus_L3'], sl, pC[rows, bestC], labs2[rows, bestC])

        for ch, st in state.items():
            pol_out = {}
            for pname, mask in target_pol_mask.items():
                mp = st['min_p'][mask]
                pol_out[pname] = {
                    'n_targets': int(mask.sum()),
                    'escape_rate': round(float((mp < taus[pname]).mean()), 6) if mask.sum() else None,
                }
            entry = {'policies': pol_out, 'mean_min_p_q80': round(float(st['min_p'][target_pol_mask['top20pct_reject']].mean()), 6)}
            if ch == 'L2_plus_L3' and b == 0.0:
                mask20 = target_pol_mask['top20pct_reject']
                esc = st['min_p'][mask20] < taus['top20pct_reject']
                cnt = Counter(st['src'][mask20][esc].tolist())
                cnt.pop('__orig__', None)
                entry['b0_top20_escape_source_counts'] = dict(cnt.most_common())
            snaps[ch][f'{b:.2f}'] = entry
    return snaps


def run():
    with open(OUT_LOG, 'w', encoding='utf-8') as f:
        f.write('')
    t0 = time.time()
    log(f"启动 {datetime.now().isoformat()}")
    sub, vocabs_full, _ = base.prepare_raw_frame()
    with open(REF_S6_JSON, encoding='utf-8') as f:
        ref_s6 = json.load(f)

    per_seed = []
    for si, seed in enumerate(SEEDS):
        tr, te = train_test_split(sub, test_size=0.3, random_state=seed, stratify=sub['TARGET'])
        tr = tr.reset_index(drop=True)
        te = te.reset_index(drop=True)
        ytr, yte = tr['TARGET'].values, te['TARGET'].values

        fb = base.MatrixBuilder(tr, {c: list(vocabs_full[c]) for c in base.FIXED_CAT_COLS + base.ATTACK_CAT_COLS})
        Xtr_full, Xte_full = fb.build(tr), fb.build(te)
        kept26_names = []
        for name in fb.feature_names:
            if name in EXCLUDED_NUM_FEATURES:
                continue
            if any(name.startswith(f'{g}=') for g in base.ATTACK_CAT_COLS):
                continue
            kept26_names.append(name)
        assert len(kept26_names) == 26, f'kept 特征数 {len(kept26_names)} != 26'

        l1 = ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3', 'age_years']
        lreg = ['DAYS_REGISTRATION', 'DAYS_ID_PUBLISH']
        l2 = ['annuity_to_credit', 'credit_to_goods']
        l3 = [n for n in kept26_names if n not in (l1 + lreg + l2)]
        all_layers = l1 + lreg + l2 + l3
        assert sorted(all_layers) == sorted(kept26_names) and len(set(all_layers)) == len(all_layers)

        subsets = {
            'L1_only': l1,
            'L1_Lreg': l1 + lreg,
            'no_L3': l1 + lreg + l2,
            'full26': l1 + lreg + l2 + l3,
        }
        fitted = {}
        entry = {'seed': seed, 'models': {}}
        for tag, names in subsets.items():
            cols = [fb.idx[n] if n in fb.idx else fb.feature_names.index(n) for n in names]
            model = base.make_models(seed, names)[0]
            model.fit(Xtr_full[:, cols], ytr)
            p_tr = model.predict_proba(Xtr_full[:, cols])[:, 1]
            p_te = model.predict_proba(Xte_full[:, cols])[:, 1]
            auc = float(roc_auc_score(yte, p_te))
            taus = {pn: float(np.quantile(p_tr, q)) for pn, q in POLICY_QUANTILES.items()}
            tpr20 = float(np.mean(p_te[yte == 1] >= taus['top20pct_reject']))
            fpr20 = float(np.mean(p_te[yte == 0] >= taus['top20pct_reject']))
            fitted[tag] = (model, cols, names, p_te, taus)
            entry['models'][tag] = {
                'n_features': len(names), 'feature_names': names,
                'auc_test': round(auc, 6), 'defaulter_recall_q80': round(tpr20, 6),
                'good_customer_fpr_q80': round(fpr20, 6),
            }
            if tag == 'full26':
                exp_auc = ref_s6['per_seed'][si]['pure_fact_baseline']['auc_test']
                assert round(auc, 6) == exp_auc, f'full26 AUC 与第6节不一致: {auc} vs {exp_auc}'

        # 对 full26 与 L1_only 分别做放开 L2+L3 攻击白名单的黑盒搜索
        attacks = {}
        for tag in ['full26', 'L1_only']:
            model, cols, names, p_te, taus = fitted[tag]
            Xte_mod = Xte_full[:, cols]
            # 为在统一全空间函数中搜索后切回模型列，包装一个切片 predict 适配器
            class SubsetModel:
                def predict_proba(self, Xfull):
                    return model.predict_proba(Xfull[:, cols])
            idxs = np.where((yte == 1) & (p_te >= taus['top20pct_reject']))[0]
            target_pol_mask = {pn: (p_te[idxs] >= tau) for pn, tau in taus.items()}
            snaps = attack_surface(SubsetModel(), fb, Xte_full[idxs], idxs, target_pol_mask, taus)
            attacks[tag] = snaps
            entry['models'][tag]['attack_L2_L3'] = snaps

        b0_26 = attacks['full26']['L2_plus_L3']['0.00']['policies']['top20pct_reject']['escape_rate']
        b05_26 = attacks['full26']['L2_plus_L3']['0.50']['policies']['top20pct_reject']['escape_rate']
        b05_l2only_26 = attacks['full26']['L2_only']['0.50']['policies']['top20pct_reject']['escape_rate']
        b0_l1 = attacks['L1_only']['L2_plus_L3']['0.00']['policies']['top20pct_reject']['escape_rate']
        l3_gain = entry['models']['full26']['auc_test'] - entry['models']['no_L3']['auc_test']
        entry['l3_auc_gain_over_no_L3'] = round(l3_gain, 6)
        # 补充：剔除极端稀有性别哑变量 CODE_GENDER->XNA 后的攻击表现，区分缩放伪影与其他自声明字段效应
        model, cols, names, p_te, taus = fitted['full26']
        class SubsetModel2:
            def predict_proba(self, Xfull):
                return model.predict_proba(Xfull[:, cols])
        snaps_no_xna = attack_surface(SubsetModel2(), fb, Xte_full[idxs], idxs, target_pol_mask, taus,
                                      exclude_exact_labels={'CODE_GENDER->XNA'})
        entry['models']['full26']['attack_L2_L3_excluding_CODE_GENDER_XNA'] = snaps_no_xna
        gender_vc = tr['CODE_GENDER'].astype(str).value_counts().to_dict()
        xna_mask = tr['CODE_GENDER'].astype(str).values == 'XNA'
        entry['code_gender_train_stats'] = {
            'counts_by_label': {str(k): int(v) for k, v in gender_vc.items()},
            'xna_default_count': int(ytr[xna_mask].sum()),
        }
        b0_26_noxna = snaps_no_xna['L2_plus_L3']['0.00']['policies']['top20pct_reject']['escape_rate']
        log(f"  补充 seed={seed}: 剔除 CODE_GENDER->XNA 后 b0 逃逸={b0_26_noxna:.4f}，训练集 CODE_GENDER 分布={entry['code_gender_train_stats']['counts_by_label']} XNA违约数={entry['code_gender_train_stats']['xna_default_count']}")

        per_seed.append(entry)
        log(f"seed={seed} AUC: L1={entry['models']['L1_only']['auc_test']:.4f} L1+Lreg={entry['models']['L1_Lreg']['auc_test']:.4f} "
            f"noL3={entry['models']['no_L3']['auc_test']:.4f} full26={entry['models']['full26']['auc_test']:.4f} (L3增量={l3_gain:+.4f}) | "
            f"full26放开L2+L3攻击 b0={b0_26:.4f} b0.5={b05_26:.4f}(纯L2 b0.5={b05_l2only_26:.4f}) | L1_only b0攻击={b0_l1:.4f}")

    aucs = {tag: [e['models'][tag]['auc_test'] for e in per_seed] for tag in ['L1_only', 'L1_Lreg', 'no_L3', 'full26']}
    recs = {tag: [e['models'][tag]['defaulter_recall_q80'] for e in per_seed] for tag in ['L1_only', 'no_L3', 'full26']}
    b0_list = [e['models']['full26']['attack_L2_L3']['L2_plus_L3']['0.00']['policies']['top20pct_reject']['escape_rate'] for e in per_seed]
    b05_list = [e['models']['full26']['attack_L2_L3']['L2_plus_L3']['0.50']['policies']['top20pct_reject']['escape_rate'] for e in per_seed]
    b05_l2_list = [e['models']['full26']['attack_L2_only']['0.50']['policies']['top20pct_reject']['escape_rate'] if 'attack_L2_only' in e['models']['full26'] else e['models']['full26']['attack_L2_L3']['L2_only']['0.50']['policies']['top20pct_reject']['escape_rate'] for e in per_seed]
    l3_gains = [e['l3_auc_gain_over_no_L3'] for e in per_seed]
    l1_b0_list = [e['models']['L1_only']['attack_L2_L3']['L2_plus_L3']['0.00']['policies']['top20pct_reject']['escape_rate'] for e in per_seed]

    cnt_sources = Counter()
    for e in per_seed:
        cnt_sources.update(e['models']['full26']['attack_L2_L3']['L2_plus_L3']['0.00']['b0_top20_escape_source_counts'])

    def msd(v):
        return [round(float(np.mean(v)), 6), round(float(np.std(v, ddof=1)), 6)]

    summary = {
        'auc_mean_sd': {k: msd(v) for k, v in aucs.items()},
        'q80_defaulter_recall_mean': {k: round(float(np.mean(v)), 6) for k, v in recs.items()},
        'full26_attack_b0_top20_mean_sd': msd(b0_list),
        'full26_attack_b0.5_top20_mean_sd': msd(b05_list),
        'full26_attack_L2_only_b0.5_top20_mean_sd': msd(b05_l2_list),
        'full26_attack_b0_excluding_CODE_GENDER_XNA_mean_sd': msd([e['models']['full26']['attack_L2_L3_excluding_CODE_GENDER_XNA']['L2_plus_L3']['0.00']['policies']['top20pct_reject']['escape_rate'] for e in per_seed]),
        'full26_L3_atomic_escape_source_top15_over_10_seeds': cnt_sources.most_common(15),
        'l3_auc_gain_over_no_L3_mean_sd': msd(l3_gains),
        'L1_only_attack_b0_all_zero': all(v == 0.0 for v in l1_b0_list),
        'preregistered_criteria': {
            'surface_escape_gt_30pct': float(np.mean(b0_list)) > 0.30,
            'l3_auc_gain_gt_0_015': float(np.mean(l3_gains)) > 0.015,
            'L1_auc_ge_0_70': float(np.mean(aucs['L1_only'])) >= 0.70,
            'L1_auc_lt_0_68': float(np.mean(aucs['L1_only'])) < 0.68,
            'L1_recall_within_2pp_of_full26': abs(float(np.mean(recs['L1_only'])) - float(np.mean(recs['full26']))) <= 0.02,
        },
    }
    out = {
        'generated_at': datetime.now().isoformat(),
        'elapsed_sec': round(time.time() - t0, 2),
        'seeds': SEEDS, 'budgets': BUDGETS,
        'layers': {'L1': l1, 'L_reg': lreg, 'L2': l2, 'L3': l3},
        'summary': summary, 'per_seed': per_seed,
    }
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    log('汇总: ' + json.dumps(summary, ensure_ascii=False))
    log(f"完成，用时 {time.time() - t0:.1f}s")


if __name__ == '__main__':
    run()

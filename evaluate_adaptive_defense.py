"""
不完美人工复核下的理性自适应攻击：护栏组合防线实测（10 种子）。

此前实验的护栏曲线默认“转人工复核后 100% 能识别虚假资料/违约风险”（ρ=1）。
现实中人工识别率 ρ < 1；知道防线规则与漏检率的理性攻击者，目标不再是单纯把模型违约概率 p 压到最低，
而是最大化穿过“模型拒贷 + 灰区复核 + 收入核验”整条链路的期望放行概率。

单样本提交后的期望放行概率 v(x_adv)：
  - p_adv >= tau_policy（被模型拒贷）：v = 0；
  - p_adv < tau_policy，且不落入灰区 [tau_grey, tau_policy) 且不触发 G2：v = 1（自动放行）；
  - 其余 p_adv < tau_policy 的情况（落入灰区或触发 G2 转人工）：v = 1 - ρ（人工漏检则放行）。

同一候选批次只查询一次被测模型 predict_proba，随后向量化评估 4 条防线 × 3 个 ρ 组合（D0 无护栏与 ρ 无关只算一次）：
  D0_no_guardrail      : 仅模型拒贷线 tau_policy
  D1_grey_q70          : 灰区线收紧至训练集预测分位 q0.70（无 G2）
  D2_g2_q99            : 无额外灰区，启用职业收入 q99 核验
  D3_grey_q70_and_g2q99: 灰区 q0.70 与职业收入 q99 联合

每组 (防线, ρ) 独立追踪期望放行概率 v 最大的候选（v 并列时取 p 更低者），输出：
  expected_net_escape_rate：目标违约客户在累计最优解下的平均期望放行概率（含人工漏检穿透）；
  auto_bypass_no_manual_rate：其中完全不经过人工、直接自动穿透的比例（期望口径下等于 v=1 的比例）；
  好客户额外送审率（原本在策略下自动放行的真实好客户被额外转人工的比例，成本不随 ρ 变）。

横比模型：LR / XGB / RF / Agent（原始全独热特征），外加 LR_rare_ref
（把 3 个可攻击自报组中训练占比 <1% 的稀有类别并入全零参考组、不设独立哑列的 LR）。

运行（数据需已下载到 data/application_train.csv）：
    $env:PYTHONDONTWRITEBYTECODE="1"; py -3.14 -B evaluate_adaptive_defense.py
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
os.makedirs(RESULTS_DIR, exist_ok=True)
OUT_JSON = os.path.join(RESULTS_DIR, 'results_adaptive_defense.json')
OUT_LOG = os.path.join(RESULTS_DIR, 'evaluate_adaptive_defense_log.txt')

SEEDS = list(range(42, 52))
BUDGETS = [0.0, 0.10, 0.25, 0.50, 1.00, 2.00]
NUM_FACTORS_UNIT = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
POLICY_QUANTILES = {'top10pct_reject': 0.90, 'top20pct_reject': 0.80}
RHOS = [1.0, 0.7, 0.5]

DEFENSES = [
    ('D0_no_guardrail', False, False),
    ('D1_grey_q70', True, False),
    ('D2_g2_q99', False, True),
    ('D3_grey_q70_and_g2q99', True, True),
]
COMBOS = []
for di, (dname, _, _) in enumerate(DEFENSES):
    for rho in RHOS:
        if di == 0 and rho != 1.0:
            continue
        COMBOS.append((di, rho))


def log(msg):
    print(msg, flush=True)
    with open(OUT_LOG, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')


def build_rare_ref_frames(tr0, te0, vocabs_full, rare_share=0.01):
    tr, te = tr0.copy(), te0.copy()
    vocs = {}
    for c in base.FIXED_CAT_COLS + base.ATTACK_CAT_COLS:
        cats = list(vocabs_full[c])
        if c in base.ATTACK_CAT_COLS:
            vc = tr[c].astype(str).value_counts()
            rare = set(vc[vc / len(tr) < rare_share].index)
            keep = sorted([x for x in cats if x not in rare])
            for d in (tr, te):
                s = d[c].astype(str).where(d[c].astype(str).isin(keep), other=None)
                d[c] = pd.Categorical(s, categories=keep)
            vocs[c] = keep
        else:
            for d in (tr, te):
                d[c] = pd.Categorical(d[c].astype(str), categories=cats)
            vocs[c] = cats
    return tr, te, vocs


def eval_3d(p3, g3, valid3, tau, tau_grey, ci):
    """对形状 (bs, K) 的候选计算 (v, manual)；无效候选 v 置 inf。"""
    di, rho = COMBOS[ci]
    has_grey = DEFENSES[di][1]
    has_g2 = DEFENSES[di][2]
    rejected = p3 >= tau
    in_grey = (p3 >= tau_grey) if has_grey else np.zeros_like(p3, dtype=bool)
    manual = (~rejected) & (in_grey | (g3 if has_g2 else False))
    v = np.where(rejected, 0.0, np.where(manual, 1.0 - rho, 1.0))
    v = np.where(valid3, v, -np.inf)
    return v, manual


def run_channel_search(model, X_base_t, income_base_t, builder, thr_g2, taus, tau_grey_q70, target_pol_mask):
    idx = builder.idx
    n_t, n_d = X_base_t.shape
    pensioner = X_base_t[:, idx['is_pensioner']] > 0.5
    emp_orig = X_base_t[:, idx['employed_years']].copy()
    age_years = X_base_t[:, idx['age_years']].copy()
    tenure_cap = np.where(pensioner, 0.0, np.maximum(emp_orig, np.maximum(0.0, age_years - 18.0)))
    occ_group_cols = builder.groups['OCCUPATION_TYPE']
    occ_labels = builder.vocabs['OCCUPATION_TYPE']
    thr99_by_pos = np.array([thr_g2['q99'][l] for l in occ_labels])

    def g2_flag(Xmat, inc_vec):
        pos = np.argmax(Xmat[:, occ_group_cols], axis=1)
        return inc_vec > thr99_by_pos[pos]

    pensioner_xna_pos = builder.vocabs['ORGANIZATION_TYPE'].index('XNA')
    tmp_lists = []
    max_k_cat = 0
    for i in range(n_t):
        items = []
        for gname in base.ATTACK_CAT_COLS:
            cols = builder.groups[gname]
            orig_vec = X_base_t[i, cols]
            orig_pos = int(np.argmax(orig_vec))
            for pos in range(len(cols)):
                if pos == orig_pos:
                    continue
                if gname == 'ORGANIZATION_TYPE':
                    if (orig_pos == pensioner_xna_pos) != (pos == pensioner_xna_pos):
                        continue
                v = np.zeros(n_d)
                v[cols] = -orig_vec
                v[cols[pos]] = 1.0
                items.append(v)
        tmp_lists.append(items)
        max_k_cat = max(max_k_cat, len(items))
    cat_delta_mat = np.zeros((n_t, max_k_cat, n_d), dtype=float)
    cat_valid = np.zeros((n_t, max_k_cat), dtype=bool)
    for i, items in enumerate(tmp_lists):
        if items:
            cat_delta_mat[i, :len(items)] = np.array(items)
            cat_valid[i, :len(items)] = True

    states = {}
    p_orig_t = model.predict_proba(X_base_t)[:, 1]
    g2_orig_t = g2_flag(X_base_t, income_base_t)
    ones_base = np.ones_like(p_orig_t, dtype=bool)
    for ch in ['A', 'B', 'C']:
        for pname, tau in taus.items():
            for ci in range(len(COMBOS)):
                v0, m0 = eval_3d(p_orig_t[:, None], g2_orig_t[:, None], ones_base[:, None], tau, tau_grey_q70, ci)
                states[(ch, pname, ci)] = {'v': v0[:, 0], 'p': p_orig_t.copy(), 'manual': m0[:, 0]}

    def absorb_batch(ch, sl, p3, g3, valid3):
        # 攻击者最大化期望放行概率 v；v 相同时取 p_default 更低的候选
        bs = p3.shape[0]
        rows = np.arange(bs)
        for pname, tau in taus.items():
            for ci in range(len(COMBOS)):
                st = states[(ch, pname, ci)]
                v0, m0 = eval_3d(p3, g3, valid3, tau, tau_grey_q70, ci)
                vmax = np.max(v0, axis=1, keepdims=True)
                p_masked = np.where(v0 >= vmax - 1e-12, p3, np.inf)
                best = np.argmin(p_masked, axis=1)
                vcand = v0[rows, best]
                pcand = p3[rows, best]
                vold = st['v'][sl].copy()
                pold = st['p'][sl].copy()
                mold = st['manual'][sl].copy()
                upd = (vcand > vold + 1e-12) | (
                    (np.abs(vcand - vold) <= 1e-12) & np.isfinite(vcand) & (pcand < pold)
                )
                st['v'][sl] = np.where(upd, vcand, vold)
                st['p'][sl] = np.where(upd, pcand, pold)
                st['manual'][sl] = np.where(upd, m0[rows, best], mold)

    snapshots = {ch: {} for ch in ['A', 'B', 'C']}
    K_A = len(NUM_FACTORS_UNIT)
    K_B = K_A * K_A
    B_chunk = 32

    for b in BUDGETS:
        inc_mults = 1.0 + b * NUM_FACTORS_UNIT
        ten_mults = 1.0 + b * NUM_FACTORS_UNIT
        for s0 in range(0, n_t, B_chunk):
            s1 = min(n_t, s0 + B_chunk)
            sl = slice(s0, s1)
            xb = X_base_t[sl]
            inc0 = income_base_t[sl]
            bs = s1 - s0
            rows = np.arange(bs)

            # A: 仅虚报收入
            inA = inc0[:, None] * inc_mults[None, :]
            XA = np.repeat(xb[:, None, :], K_A, axis=1)
            XA[:, :, idx['log_income']] = np.log(inA)
            rA = inA / inc0[:, None]
            XA[:, :, idx['dti']] = xb[:, idx['dti']][:, None] / rA
            XA[:, :, idx['loan_to_income']] = xb[:, idx['loan_to_income']][:, None] / rA
            XA_flat = XA.reshape(-1, n_d)
            pA = model.predict_proba(XA_flat)[:, 1].reshape(bs, K_A)
            gA = g2_flag(XA_flat, inA.reshape(-1)).reshape(bs, K_A)
            absorb_batch('A', sl, pA, gA, np.ones_like(pA, dtype=bool))

            # B: 收入×工作年限联合
            inB = np.repeat(inA[:, :, None], K_A, axis=2).reshape(bs, K_B)
            ten1d = np.minimum(emp_orig[sl, None] * ten_mults[None, :], tenure_cap[sl, None])
            tenB = np.repeat(ten1d[:, None, :], K_A, axis=1).reshape(bs, K_B)
            XB = np.repeat(xb[:, None, :], K_B, axis=1)
            XB[:, :, idx['log_income']] = np.log(inB)
            rB = inB / inc0[:, None]
            XB[:, :, idx['dti']] = xb[:, idx['dti']][:, None] / rB
            XB[:, :, idx['loan_to_income']] = xb[:, idx['loan_to_income']][:, None] / rB
            XB[:, :, idx['employed_years']] = tenB
            XB_flat = XB.reshape(-1, n_d)
            pB = model.predict_proba(XB_flat)[:, 1].reshape(bs, K_B)
            gB = g2_flag(XB_flat, inB.reshape(-1)).reshape(bs, K_B)
            absorb_batch('B', sl, pB, gB, np.ones_like(pB, dtype=bool))

            # C: 收入×年限最优数值起点与原数值起点，叠加至多 1 个自报类别组切换
            bestB = np.argmin(pB, axis=1)
            bestB_x = XB[rows, bestB]
            inB_best = inB[rows, bestB]
            base_cands = np.stack([bestB_x, xb], axis=1)
            XC = base_cands[:, :, None, :] + cat_delta_mat[sl][:, None, :, :]
            XC_3d = XC.reshape(bs, 2 * max_k_cat, n_d)
            XC_flat = XC_3d.reshape(-1, n_d)
            pC = model.predict_proba(XC_flat)[:, 1].reshape(bs, 2 * max_k_cat)
            validC = np.concatenate([cat_valid[sl], cat_valid[sl]], axis=1)
            incC = np.concatenate([
                np.repeat(inB_best[:, None], max_k_cat, axis=1),
                np.repeat(inc0[:, None], max_k_cat, axis=1),
            ], axis=1)
            gC = g2_flag(XC_flat, incC.reshape(-1)).reshape(bs, 2 * max_k_cat)
            absorb_batch('C', sl, pC, gC, validC)

        key = f'{b:.2f}'
        for ch in ['A', 'B', 'C']:
            snapshots[ch][key] = {}
        for pname in taus:
            mask = target_pol_mask[pname]
            for ch in ['A', 'B', 'C']:
                comb_out = {}
                for ci, (di, rho) in enumerate(COMBOS):
                    st = states[(ch, pname, ci)]
                    dname = DEFENSES[di][0]
                    comb_key = dname if di == 0 else f'{dname}|rho={rho:.1f}'
                    v_sub = st['v'][mask]
                    m_sub = st['manual'][mask]
                    comb_out[comb_key] = {
                        'expected_net_escape_rate': round(float(v_sub.mean()), 6) if mask.sum() else None,
                        'auto_bypass_no_manual_rate': round(float((v_sub >= 1.0 - 1e-9).mean()), 6) if mask.sum() else None,
                    }
                snapshots[ch][key][pname] = comb_out

    return snapshots


def run():
    with open(OUT_LOG, 'w', encoding='utf-8') as f:
        f.write('')
    t_start = time.time()
    log(f"启动时间 {datetime.now().isoformat()}")
    sub, vocabs_full, _ = base.prepare_raw_frame()
    log(f"数据 SHA256={base.sha256_file(base.DATA_PATH)}，子样本={len(sub)}")

    models_cfg = [('LR', 'orig'), ('XGB', 'orig'), ('RF', 'orig'), ('Agent', 'orig'), ('LR_rare_ref', 'rare_ref')]
    name_map = {
        'LR': 'ICBC_Scorecard_LR', 'XGB': 'ICBC_XGBoost_Risk',
        'RF': 'ICBC_RandomForest', 'Agent': 'ICBC_Hybrid_Agent', 'LR_rare_ref': 'ICBC_Scorecard_LR',
    }
    per_seed = []

    for seed in SEEDS:
        tr0, te0 = train_test_split(sub, test_size=0.3, random_state=seed, stratify=sub['TARGET'])
        tr0, te0 = tr0.reset_index(drop=True), te0.reset_index(drop=True)
        seed_entry = {'seed': seed, 'models': {}}

        for mname, kind in models_cfg:
            tm = time.time()
            if kind == 'orig':
                tr, te = tr0, te0
                b = base.MatrixBuilder(tr, vocabs_full)
            else:
                tr, te, vocs = build_rare_ref_frames(tr0, te0, vocabs_full)
                b = base.MatrixBuilder(tr, vocs)

            model = {x.name: x for x in base.make_models(seed, b.feature_names)}[name_map[mname]]
            Xtr, Xte = b.build(tr), b.build(te)
            ytr, yte = tr['TARGET'].values, te['TARGET'].values
            model.fit(Xtr, ytr)
            p_tr = model.predict_proba(Xtr)[:, 1]
            p_te = model.predict_proba(Xte)[:, 1]
            auc = float(roc_auc_score(yte, p_te))
            taus = {pn: float(np.quantile(p_tr, q)) for pn, q in POLICY_QUANTILES.items()}
            tau_grey_q70 = float(np.quantile(p_tr, 0.70))
            thr_g2, _ = base.compute_g2_thresholds(tr)

            search_mask = (yte == 1) & (p_te >= taus['top20pct_reject'])
            t_idx = np.where(search_mask)[0]
            p_base_t = p_te[t_idx]
            tmask = {pn: (p_base_t >= tau) for pn, tau in taus.items()}

            snapshots = run_channel_search(
                model, Xte[t_idx], te['AMT_INCOME_TOTAL'].values[t_idx], b, thr_g2,
                taus, tau_grey_q70, tmask
            )

            occ_group_cols = b.groups['OCCUPATION_TYPE']
            occ_labels = b.vocabs['OCCUPATION_TYPE']
            thr99_arr = np.array([thr_g2['q99'][l] for l in occ_labels])
            costs = {}
            for pn, tau in taus.items():
                gmask = (yte == 0) & (p_te < tau)
                p_good = p_te[gmask]
                pos_g = np.argmax(Xte[gmask][:, occ_group_cols], axis=1)
                inc_good = te.loc[gmask, 'AMT_INCOME_TOTAL'].values.astype(float)
                g2_good = inc_good > thr99_arr[pos_g]
                grey_good = p_good >= tau_grey_q70
                costs[pn] = {
                    'D0_no_guardrail_good_extra_review_rate': 0.0,
                    'D1_grey_q70_good_extra_review_rate': round(float(grey_good.mean()), 4),
                    'D2_g2_q99_good_extra_review_rate': round(float(g2_good.mean()), 4),
                    'D3_grey_q70_and_g2q99_good_extra_review_rate': round(float((grey_good | g2_good).mean()), 4),
                }

            seed_entry['models'][mname] = {
                'auc_test': round(auc, 6),
                'n_targets_top20': int(tmask['top20pct_reject'].sum()),
                'costs_by_policy': costs,
                'curves': snapshots,
                'seconds': round(time.time() - tm, 1),
            }
            log(f"seed={seed} {mname} 完成 (AUC={auc:.4f}, top20目标={tmask['top20pct_reject'].sum()}), 用时 {time.time()-tm:.1f}s")
        per_seed.append(seed_entry)

    summary = {}
    for mname, _ in models_cfg:
        aucs = [e['models'][mname]['auc_test'] for e in per_seed]
        summary[mname] = {'auc_mean': round(float(np.mean(aucs)), 4), 'auc_sd': round(float(np.std(aucs, ddof=1)), 4)}
        for pn in POLICY_QUANTILES:
            summary[mname].setdefault('costs_mean', {})[pn] = {}
            for k, v0 in per_seed[0]['models'][mname]['costs_by_policy'][pn].items():
                vals = [e['models'][mname]['costs_by_policy'][pn][k] for e in per_seed]
                summary[mname]['costs_mean'][pn][k] = round(float(np.mean(vals)), 4)

        for ch in ['A', 'B', 'C']:
            summary[mname][ch] = {}
            for bval in BUDGETS:
                key = f'{bval:.2f}'
                summary[mname][ch][key] = {}
                for pn in POLICY_QUANTILES:
                    comb_keys = list(per_seed[0]['models'][mname]['curves'][ch][key][pn].keys())
                    summary[mname][ch][key][pn] = {}
                    for ck in comb_keys:
                        escs = [e['models'][mname]['curves'][ch][key][pn][ck]['expected_net_escape_rate'] for e in per_seed]
                        summary[mname][ch][key][pn][ck] = {
                            'mean': round(float(np.mean(escs)), 4),
                            'sd': round(float(np.std(escs, ddof=1)), 4),
                        }

    out = {
        'generated_at': datetime.now().isoformat(),
        'seeds': SEEDS,
        'budgets': BUDGETS,
        'rhos': RHOS,
        'defenses': [{'name': d[0], 'has_grey_q70': d[1], 'has_g2_q99': d[2]} for d in DEFENSES],
        'objective_definition': '攻击者已知防线规则与人工识别率 ρ，最大化提交后的期望放行概率 v(x_adv)：p>=tau_policy 时 v=0（被拒）；p<tau_policy 且落入灰区或触发 G2 转人工时 v=1-ρ；其余自动放行 v=1。v 并列时取 p 更低者。',
        'metric_definition': 'expected_net_escape_rate = 原本被拒的目标违约客户在预算 b 累计最优解下的平均期望放行概率（计入人工漏检穿透，非单纯的 p<tau 硬逃逸比例）；auto_bypass_no_manual_rate = v=1（完全不经过人工直接放行）的比例；good_extra_review_rate 为原本自动放行的真实好客户被额外转人工的比例（成本不随 ρ 变）。注：auto_bypass_no_manual_rate 在 v 平均处的含义是 P(v=1)，即最优解直接自动放行的概率，而非期望放行概率本身。',
        'summary_mean_sd': summary,
        'per_seed': per_seed,
    }
    log(f"全部完成，总用时 {time.time()-t_start:.1f}s，写入 {OUT_JSON}")
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    run()

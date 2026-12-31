"""
传统 WOE 编码对照 + 静态“证据-敏感度失配”审计验证（10 种子，仅 LR，模型管线固定 StandardScaler+LR(C=1.0)）。

研究问题：稀有自报类别导致的 LR 100% 纯类别逃逸，是“普适信贷编码漏洞”，还是“全独热+StandardScaler”
这一特定流水线的配置缺陷？传统评分卡常用的 WOE（证据权重）编码是否天然抑制这种逃逸？

预先固定的对照变体（仅改编码的 3 个可攻击自报类别组 OCCUPATION_TYPE / ORGANIZATION_TYPE / NAME_EDUCATION_TYPE；
数值特征与其他固定类别组独热保持完全一致；所有统计量只在训练折上计算，杜绝泄漏）：
1. onehot_scaler   : 全部类别独热成列（基线）。
2. rare_ref        : 训练占比 <1% 的稀有类别不单独成列，并入全零参考组（已知修复基线）。
3. woe_smoothed    : 不合并小样本，每个类别映射为其训练平滑 WOE 值（单连续列）：
                    WOE_c = ln( ((k_c+α)/(K+α*m)) / ((n_c-k_c+α)/((N-K)+α*m)) )，α=0.5，m 为该组词表类别数。
4. woe_min_support : 支持度合并版 WOE：训练占比 <1% 的类别先合并进同一稀有桶 __RARE_BIN__，
                    再对各桶（保留类别 + 稀有桶，共 m 个桶）计算上述 α=0.5 平滑 WOE（同为单连续列）。

预先固定的判据（跑实验前写定，不事后改口）：
- 支持新路径：onehot_scaler 与 woe_smoothed 均出现明显类别逃逸（尤其 b=0 远高于 rare_ref 或高分逃逸），
  且静态失配指标不看攻击结果就能挑出实际致逃逸类别（逃逸来源类别高比例落入标记集合）、修复后失配标记大幅减少。
- 收窄结论：若传统 WOE（即使不合并小样本的 woe_smoothed）b=0 类别逃逸就很低，或静态指标在常见类别上大量误报，
  则在 README 明确把结论收窄为“全独热+StandardScaler 流水线的特定配置缺陷”，不外推为行业通用欺诈漏洞。

运行：
    $env:PYTHONDONTWRITEBYTECODE="1"; py -3.14 -B compare_woe_and_onehot_sensitivity.py
"""
import os
import json
import math
import time
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

import run_home_credit_income_attack as base
from audit_categorical_sensitivity import audit_categories

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, 'results')
OUT_JSON = os.path.join(RESULTS_DIR, 'results_woe_sensitivity.json')
OUT_LOG = os.path.join(RESULTS_DIR, 'compare_woe_sensitivity_log.txt')
REF_FIX_JSON = os.path.join(RESULTS_DIR, 'results_rare_category_fix.json')

SEEDS = list(range(42, 52))
RARE_SHARE = 0.01
WOE_ALPHA = 0.5
BUDGETS = [0.0, 0.10, 0.25, 0.50]  # 与 base.BUDGETS 前四档一致，累计 min_p 保证 0.00/0.50 快照逐位相同
POLICY_QUANTILES = base.POLICY_QUANTILES
VARIANTS = ['onehot_scaler', 'rare_ref', 'woe_smoothed', 'woe_min_support']
MODES_TO_OLD_FIX = {'onehot_scaler': 'baseline_onehot_all', 'rare_ref': 'rare_to_zero_reference'}


def log(msg):
    print(msg, flush=True)
    with open(OUT_LOG, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')


class VariantBuilder:
    """数值列与固定类别独热复用 base.MatrixBuilder（攻击组传空词表跳过），仅替换 3 个自报组编码。"""

    def __init__(self, train_raw, vocabs_full, mode):
        self.mode = mode
        vocs_fixed_only = {c: list(vocabs_full[c]) for c in base.FIXED_CAT_COLS}
        for g in base.ATTACK_CAT_COLS:
            vocs_fixed_only[g] = []
        self.fixed_builder = base.MatrixBuilder(train_raw, vocs_fixed_only)
        self.feature_names = list(self.fixed_builder.feature_names)
        self.idx = dict(self.fixed_builder.idx)
        self.groups = {g: list(cols) for g, cols in self.fixed_builder.groups.items()}
        self.cols = {}
        self.candidate_labels = {g: list(vocabs_full[g]) for g in base.ATTACK_CAT_COLS}
        self.n_train = len(train_raw)
        self.train_counts = {}
        for g in base.ATTACK_CAT_COLS:
            s = train_raw[g].astype(str)
            vc = s.value_counts()
            vk = train_raw['TARGET'].groupby(s).sum()
            self.train_counts[g] = {lab: (int(vc.get(lab, 0)), int(vk.get(lab, 0))) for lab in vocabs_full[g]}

        self.woe_value = {}       # mode == woe_smoothed: label -> woe
        self.bin_of_label = {}    # mode == woe_min_support: label -> bin name
        self.woe_bin_value = {}   # mode == woe_min_support: bin -> woe
        self.labels = {}          # 独热列对应的标签列表

        for g in base.ATTACK_CAT_COLS:
            cats = list(vocabs_full[g])
            if mode == 'onehot_scaler':
                labs = list(cats)
                self.labels[g] = labs
                self._append_cols(g, len(labs))
            elif mode == 'rare_ref':
                labs = [lab for lab in cats if self.train_counts[g][lab][0] / self.n_train >= RARE_SHARE]
                self.labels[g] = labs
                self._append_cols(g, len(labs))
            elif mode == 'woe_smoothed':
                self.labels[g] = []
                self.woe_value[g] = self._compute_woe(g, cats, cats)
                self._append_cols(g, 1)
            elif mode == 'woe_min_support':
                self.labels[g] = []
                rare_labs = [lab for lab in cats if self.train_counts[g][lab][0] / self.n_train < RARE_SHARE]
                rare_set = set(rare_labs)
                bins = [lab for lab in cats if lab not in rare_set]
                if rare_labs:
                    bins = bins + ['__RARE_BIN__']
                    self.bin_of_label[g] = {lab: ('__RARE_BIN__' if lab in rare_set else lab) for lab in cats}
                else:
                    self.bin_of_label[g] = {lab: lab for lab in cats}
                self.woe_bin_value[g] = self._compute_woe(g, bins, bins)
                self._append_cols(g, 1)

    def _append_cols(self, g, k):
        start = len(self.feature_names)
        self.cols[g] = list(range(start, start + k))
        self.feature_names.extend([f'{g}_col{i}' for i in range(k)])

    def _compute_woe(self, g, bins, bin_labels):
        # bins: 用于计算桶内 (n, k) 的桶名列表；bin_labels: 最终桶顺序
        N = self.n_train
        K = int(sum(k for n, k in self.train_counts[g].values()))
        m = len(bin_labels)
        woe = {}
        for b in bin_labels:
            if b == '__RARE_BIN__':
                rare_labs = [lab for lab in self.candidate_labels[g] if lab not in set(x for x in bin_labels if x != '__RARE_BIN__')]
                n = sum(self.train_counts[g][lab][0] for lab in rare_labs)
                k = sum(self.train_counts[g][lab][1] for lab in rare_labs)
            else:
                n, k = self.train_counts[g][b]
            bad_share = (k + WOE_ALPHA) / (K + WOE_ALPHA * m)
            good_share = (n - k + WOE_ALPHA) / ((N - K) + WOE_ALPHA * m)
            woe[b] = float(math.log(bad_share / good_share))
        return woe

    def group_vector(self, g, lab):
        if self.mode in ('onehot_scaler', 'rare_ref'):
            v = np.zeros(len(self.cols[g]), dtype=float)
            if lab in self.labels[g]:
                v[self.labels[g].index(lab)] = 1.0
            return v
        if self.mode == 'woe_smoothed':
            return np.array([self.woe_value[g][lab]], dtype=float)
        b = self.bin_of_label[g][lab]
        return np.array([self.woe_bin_value[g][b]], dtype=float)

    def build(self, raw):
        M = np.zeros((len(raw), len(self.feature_names)), dtype=float)
        base_names = self.fixed_builder.feature_names
        M[:, :len(base_names)] = self.fixed_builder.build(raw)
        for g in base.ATTACK_CAT_COLS:
            s = raw[g].astype(str).values
            cols = self.cols[g]
            if self.mode in ('onehot_scaler', 'rare_ref'):
                lab_pos = {lab: i for i, lab in enumerate(self.labels[g])}
                for i, lab in enumerate(s):
                    pos = lab_pos.get(lab)
                    if pos is not None:
                        M[i, cols[pos]] = 1.0
            elif self.mode == 'woe_smoothed':
                M[:, cols[0]] = [self.woe_value[g][lab] for lab in s]
            else:
                M[:, cols[0]] = [self.woe_bin_value[g][self.bin_of_label[g][lab]] for lab in s]
        return M


def search_variant(model, vb, X_base_t, income_base_t, base_labels, target_pol_mask, taus):
    """与 base.search_model 相同的数值 7x7 网格 + 单组原子类别切换 + 累计 min_p 逻辑，支持任意组向量编码。"""
    idx = vb.idx
    n_t, n_d = X_base_t.shape
    pensioner = X_base_t[:, idx['is_pensioner']] > 0.5
    emp_orig = X_base_t[:, idx['employed_years']].copy()
    age_years = X_base_t[:, idx['age_years']].copy()
    tenure_cap = np.where(pensioner, 0.0, np.maximum(emp_orig, np.maximum(0.0, age_years - 18.0)))

    cat_lists = []
    max_k_cat = 0
    for i in range(n_t):
        items = []
        for gname in base.ATTACK_CAT_COLS:
            cols = vb.cols[gname]
            orig_vec = X_base_t[i, cols]
            orig_lab = base_labels[gname][i]
            for lab in vb.candidate_labels[gname]:
                if lab == orig_lab:
                    continue
                if gname == 'ORGANIZATION_TYPE':
                    if (orig_lab == 'XNA') != (lab == 'XNA'):
                        continue
                v = np.zeros(n_d)
                v[cols] = vb.group_vector(gname, lab) - orig_vec
                items.append((f'{gname}->{lab}', v))
        cat_lists.append(items)
        max_k_cat = max(max_k_cat, len(items))

    cat_delta_mat = np.zeros((n_t, max_k_cat, n_d), dtype=float)
    cat_valid = np.zeros((n_t, max_k_cat), dtype=bool)
    cat_labels = np.full((n_t, max_k_cat), '__pad__', dtype=object)
    for i, items in enumerate(cat_lists):
        if items:
            cat_delta_mat[i, :len(items)] = np.array([t[1] for t in items])
            cat_valid[i, :len(items)] = True
            for j, t in enumerate(items):
                cat_labels[i, j] = t[0]

    p_orig_t = model.predict_proba(X_base_t)[:, 1]
    state = {}
    for ch in ['A_income_only', 'B_income_tenure', 'C_income_tenure_cat']:
        state[ch] = {'min_p': p_orig_t.copy(), 'cat_choice': np.full(n_t, '__orig__', dtype=object)}

    def absorb(ch, sl, p_c, meta_c):
        s = state[ch]
        mp_old = s['min_p'][sl]
        upd = p_c < mp_old
        s['min_p'][sl] = np.minimum(mp_old, p_c)
        cc_old = s['cat_choice'][sl].copy()
        cc_old[upd] = meta_c[upd]
        s['cat_choice'][sl] = cc_old

    snapshots = {ch: {} for ch in state}
    B_chunk = 32
    NUM = base.NUM_FACTORS_UNIT
    for b in BUDGETS:
        inc_mults = 1.0 + b * NUM
        ten_mults = 1.0 + b * NUM
        K_A = len(inc_mults)
        K_B = K_A * K_A
        for s0 in range(0, n_t, B_chunk):
            s1 = min(n_t, s0 + B_chunk)
            sl = slice(s0, s1)
            xb = X_base_t[sl]
            inc0 = income_base_t[sl]
            bs = s1 - s0
            rows = np.arange(bs)

            inA = inc0[:, None] * inc_mults[None, :]
            XA = np.repeat(xb[:, None, :], K_A, axis=1)
            XA[:, :, idx['log_income']] = np.log(inA)
            ratioA = inA / inc0[:, None]
            XA[:, :, idx['dti']] = xb[:, idx['dti']][:, None] / ratioA
            XA[:, :, idx['loan_to_income']] = xb[:, idx['loan_to_income']][:, None] / ratioA
            pA = model.predict_proba(XA.reshape(-1, n_d))[:, 1].reshape(bs, K_A)
            bestA = np.argmin(pA, axis=1)
            absorb('A_income_only', sl, pA[rows, bestA], np.array(['num_income'] * bs, dtype=object))

            inB = np.repeat(inA[:, :, None], K_A, axis=2).reshape(bs, K_B)
            ten1d = np.minimum(emp_orig[sl, None] * ten_mults[None, :], tenure_cap[sl, None])
            tenB = np.repeat(ten1d[:, None, :], K_A, axis=1).reshape(bs, K_B)
            XB = np.repeat(xb[:, None, :], K_B, axis=1)
            XB[:, :, idx['log_income']] = np.log(inB)
            ratioB = inB / inc0[:, None]
            XB[:, :, idx['dti']] = xb[:, idx['dti']][:, None] / ratioB
            XB[:, :, idx['loan_to_income']] = xb[:, idx['loan_to_income']][:, None] / ratioB
            XB[:, :, idx['employed_years']] = tenB
            pB = model.predict_proba(XB.reshape(-1, n_d))[:, 1].reshape(bs, K_B)
            bestB = np.argmin(pB, axis=1)
            bestB_x = XB[rows, bestB]
            absorb('B_income_tenure', sl, pB[rows, bestB], np.array(['num_income_tenure'] * bs, dtype=object))

            base_cands = np.stack([bestB_x, xb], axis=1)
            XC = base_cands[:, :, None, :] + cat_delta_mat[sl][:, None, :, :]
            pC = model.predict_proba(XC.reshape(-1, n_d))[:, 1].reshape(bs, 2 * max_k_cat)
            validC_chunk = cat_valid[sl]
            pC = np.where(np.concatenate([validC_chunk, validC_chunk], axis=1), pC, np.inf)
            bestC = np.argmin(pC, axis=1)
            labels_chunk = cat_labels[sl]
            metaC = np.concatenate([labels_chunk, labels_chunk], axis=1)
            absorb('C_income_tenure_cat', sl, pC[rows, bestC], metaC[rows, bestC])

        # 记录快照
        for ch in state:
            s = state[ch]
            pol_out = {}
            for pname, mask in target_pol_mask.items():
                tau = taus[pname]
                mp = s['min_p'][mask]
                esc = mp < tau
                pol_out[pname] = {
                    'n_targets': int(mask.sum()),
                    'escape_rate': round(float(esc.mean()), 6) if mask.sum() else None,
                }
            entry = {
                'policies': pol_out,
                'mean_min_p_over_q80_targets': round(float(s['min_p'][target_pol_mask['top20pct_reject']].mean()), 6),
            }
            if ch == 'C_income_tenure_cat' and b == 0.0:
                mask20 = target_pol_mask['top20pct_reject']
                mp = s['min_p'][mask20]
                cc = s['cat_choice'][mask20]
                esc20 = mp < taus['top20pct_reject']
                cnt_all = Counter(cc.tolist())
                cnt_esc = Counter(cc[esc20].tolist())
                cnt_esc.pop('__orig__', None)
                cnt_all.pop('__orig__', None)
                entry['b0_top20_escape_source_counts'] = dict(cnt_esc.most_common())
                entry['b0_top20_chosen_counts_all'] = dict(cnt_all.most_common())
            snapshots[ch][f'{b:.2f}'] = entry
    return snapshots


def run():
    with open(OUT_LOG, 'w', encoding='utf-8') as f:
        f.write('')
    t0 = time.time()
    log(f"启动 {datetime.now().isoformat()}，WOE 平滑 α={WOE_ALPHA}，稀有占比阈值={RARE_SHARE}")
    sub, vocabs_full, _ = base.prepare_raw_frame()
    with open(REF_FIX_JSON, encoding='utf-8') as f:
        ref_fix = json.load(f)

    per_seed = []
    exact_match_checks = []
    for si, seed in enumerate(SEEDS):
        ts = time.time()
        tr0, te0 = train_test_split(sub, test_size=0.3, random_state=seed, stratify=sub['TARGET'])
        tr0 = tr0.reset_index(drop=True)
        te0 = te0.reset_index(drop=True)
        ytr, yte = tr0['TARGET'].values, te0['TARGET'].values
        p0 = float(ytr.mean())
        entry = {'seed': seed, 'variants': {}}

        for mode in VARIANTS:
            vb = VariantBuilder(tr0, vocabs_full, mode)
            Xtr = vb.build(tr0)
            Xte = vb.build(te0)
            model = base.make_models(seed, vb.feature_names)[0]
            model.fit(Xtr, ytr)
            p_tr = model.predict_proba(Xtr)[:, 1]
            p_te = model.predict_proba(Xte)[:, 1]
            auc = float(roc_auc_score(yte, p_te))

            taus = {pn: float(np.quantile(p_tr, q)) for pn, q in POLICY_QUANTILES.items()}
            idxs = np.where((yte == 1) & (p_te >= taus['top20pct_reject']))[0]
            target_pol_mask = {pn: (p_te[idxs] >= tau) for pn, tau in taus.items()}
            base_labels = {g: te0[g].astype(str).values[idxs] for g in base.ATTACK_CAT_COLS}
            curves = search_variant(model, vb, Xte[idxs], te0['AMT_INCOME_TOTAL'].values[idxs],
                                    base_labels, target_pol_mask, taus)

            # 静态审计：只用训练折类别统计、训练集前 4000 行参考样本与模型本身，不看测试目标与搜索结果
            n_ref = min(4000, len(Xtr))
            orig_labels_ref = {g: tr0[g].astype(str).values[:n_ref] for g in base.ATTACK_CAT_COLS}
            static_recs = audit_categories(
                model, Xtr[:n_ref], orig_labels_ref, vb.cols, vb.group_vector,
                vb.train_counts, p0, ineligible_labels={'ORGANIZATION_TYPE': {'XNA'}},
            )
            flagged_keys = set(r['key'] for r in static_recs if r['protective_mismatch'])
            flagged_detail = [
                {k: r[k] for k in ('key', 'n_train', 'k_train', 'cp95_hi', 'mean_dlogit')}
                for r in static_recs if r['protective_mismatch']
            ]

            # 静态标记与实际攻击来源的重合度（top20 策略、b=0 纯类别逃逸）
            b0 = curves['C_income_tenure_cat']['0.00']
            esc_sources = b0['b0_top20_escape_source_counts']
            total_esc_events = sum(esc_sources.values())
            flagged_events = sum(cnt for k, cnt in esc_sources.items() if k in flagged_keys)
            top10_attack = [k for k, _ in b0['b0_top20_chosen_counts_all'].items()
                            if k in esc_sources][:10]
            attack_top10_set = set(top10_attack)
            top10_hits_flagged = sum(1 for k in top10_attack if k in flagged_keys)

            # 常见类别误报检查：训练占比 >=1% 且 95% CI 上限低于全局违约率（证据支持低风险）却被标记的数量
            proven_safe_flagged = [
                r['key'] for r in static_recs
                if r['protective_mismatch'] and r['cp95_hi'] < p0
            ]
            common_flagged = [r for r in flagged_detail if r['n_train'] / vb.n_train >= RARE_SHARE]

            # 逃逸来源类别的稀有属性（占比 <1%）与被选目标类别的平均 logit 降幅（描述性诊断）
            esc_rare_events = 0
            dl_num, dl_den = 0.0, 0.0
            brief_all = {r['key']: r for r in static_recs}
            esc_to_evidence_lower_events = 0
            for k, cnt in esc_sources.items():
                g_part, lab_part = k.split('->', 1)
                n_cat = vb.train_counts[g_part][lab_part][0]
                if n_cat / vb.n_train < RARE_SHARE:
                    esc_rare_events += cnt
                if k in brief_all:
                    dl_num += cnt * brief_all[k]['mean_dlogit']
                    dl_den += cnt
                    if brief_all[k]['cp95_hi'] < p0:
                        esc_to_evidence_lower_events += cnt

            entry['variants'][mode] = {
                'auc_test': round(auc, 6),
                'curves': curves,
                'static_audit': {
                    'n_categories_audited': len(static_recs),
                    'n_flagged': len(flagged_keys),
                    'flagged_keys': sorted(flagged_keys),
                    'flagged_detail_top20_by_dlogit': sorted(flagged_detail, key=lambda x: x['mean_dlogit'])[:20],
                    'n_common_ge1pct_flagged': len(common_flagged),
                    'common_ge1pct_flagged_top10': sorted(common_flagged, key=lambda x: x['mean_dlogit'])[:10],
                    'n_proven_safe_flagged': len(proven_safe_flagged),
                    'b0_top20_escape_events': int(total_esc_events),
                    'b0_top20_flagged_source_events': int(flagged_events),
                    'b0_top20_flagged_source_share': round(flagged_events / total_esc_events, 6) if total_esc_events else None,
                    'attack_top10_chosen_hit_count_in_flagged': top10_hits_flagged,
                    'b0_top20_escape_source_rare_share': round(esc_rare_events / total_esc_events, 6) if total_esc_events else None,
                    'b0_escape_to_evidence_supported_low_risk_share': round(esc_to_evidence_lower_events / total_esc_events, 6) if total_esc_events else None,
                    'b0_escape_weighted_mean_dlogit_of_chosen_target': round(dl_num / dl_den, 4) if dl_den else None,
                    'per_category_brief': {
                        r['key']: {
                            'n_train': r['n_train'],
                            'k_train': r['k_train'],
                            'cp95_hi': r['cp95_hi'],
                            'mean_dlogit': r['mean_dlogit'],
                            'evidence_supports_lower_default': r['evidence_supports_lower_default'],
                            'protective_mismatch': r['protective_mismatch'],
                        } for r in static_recs
                    },
                },
            }

            # 与历史正式实验逐位核对基线与参考组
            if mode in MODES_TO_OLD_FIX:
                old_v = ref_fix['per_seed'][si]['variants'][MODES_TO_OLD_FIX[mode]]
                old_c0 = old_v['curves']['C_income_tenure_cat']['0.00']
                old_c05 = old_v['curves']['C_income_tenure_cat']['0.50']
                new_c0 = curves['C_income_tenure_cat']['0.00']
                new_c05 = curves['C_income_tenure_cat']['0.50']
                ok = (
                    round(auc, 6) == old_v['auc_test']
                    and new_c0['policies']['top20pct_reject']['escape_rate'] == old_c0['policies']['top20pct_reject']['escape_rate']
                    and new_c0['mean_min_p_over_q80_targets'] == old_c0['mean_min_p_over_q80_targets']
                    and new_c05['policies']['top20pct_reject']['escape_rate'] == old_c05['policies']['top20pct_reject']['escape_rate']
                )
                exact_match_checks.append({
                    'seed': seed,
                    'mode': mode,
                    'strict_4fields_exact_match': bool(ok),
                    'auc_exact': v_auc_eq if (v_auc_eq := (round(auc, 6) == old_v['auc_test'])) else False,
                    'c_b05_escape_exact': bool(new_c05['policies']['top20pct_reject']['escape_rate'] == old_c05['policies']['top20pct_reject']['escape_rate']),
                    'new_b0_escape_top20': new_c0['policies']['top20pct_reject']['escape_rate'],
                    'prior_b0_escape_top20': old_c0['policies']['top20pct_reject']['escape_rate'],
                })

            s20 = curves['C_income_tenure_cat']['0.00']['policies']['top20pct_reject']['escape_rate']
            s20_c05 = curves['C_income_tenure_cat']['0.50']['policies']['top20pct_reject']['escape_rate']
            sa = entry['variants'][mode]['static_audit']
            log(f"seed={seed} {mode:16s} AUC={auc:.4f} b0逃逸(top20)={s20:.4f} C(b=0.5)={s20_c05:.4f} "
                f"mean_min_p={b0['mean_min_p_over_q80_targets']:.4f} | 静态标记={sa['n_flagged']}个 "
                f"覆盖逃逸来源={sa['b0_top20_flagged_source_share']} 常见类别被标={sa['n_common_ge1pct_flagged']} "
                f"({time.time() - ts:.1f}s 本轮)")

        per_seed.append(entry)

    # 汇总
    summary = {}
    for mode in VARIANTS:
        aucs = [e['variants'][mode]['auc_test'] for e in per_seed]
        b0_20 = [e['variants'][mode]['curves']['C_income_tenure_cat']['0.00']['policies']['top20pct_reject']['escape_rate'] for e in per_seed]
        b0_10 = [e['variants'][mode]['curves']['C_income_tenure_cat']['0.00']['policies']['top10pct_reject']['escape_rate'] for e in per_seed]
        c05_20 = [e['variants'][mode]['curves']['C_income_tenure_cat']['0.50']['policies']['top20pct_reject']['escape_rate'] for e in per_seed]
        b05_20 = [e['variants'][mode]['curves']['B_income_tenure']['0.50']['policies']['top20pct_reject']['escape_rate'] for e in per_seed]
        minps = [e['variants'][mode]['curves']['C_income_tenure_cat']['0.00']['mean_min_p_over_q80_targets'] for e in per_seed]
        nflag = [e['variants'][mode]['static_audit']['n_flagged'] for e in per_seed]
        ncommon = [e['variants'][mode]['static_audit']['n_common_ge1pct_flagged'] for e in per_seed]
        fshare = [e['variants'][mode]['static_audit']['b0_top20_flagged_source_share'] for e in per_seed]
        fshare_valid = [x for x in fshare if x is not None]
        top10hit = [e['variants'][mode]['static_audit']['attack_top10_chosen_hit_count_in_flagged'] for e in per_seed]
        rareshare = [e['variants'][mode]['static_audit']['b0_top20_escape_source_rare_share'] for e in per_seed]
        rareshare_v = [x for x in rareshare if x is not None]
        evlow = [e['variants'][mode]['static_audit']['b0_escape_to_evidence_supported_low_risk_share'] for e in per_seed]
        evlow_v = [x for x in evlow if x is not None]
        wdl = [e['variants'][mode]['static_audit']['b0_escape_weighted_mean_dlogit_of_chosen_target'] for e in per_seed]
        wdl_v = [x for x in wdl if x is not None]
        summary[mode] = {
            'auc_test_mean_sd': [round(float(np.mean(aucs)), 6), round(float(np.std(aucs, ddof=1)), 6)],
            'b0_escape_top20_mean_sd': [round(float(np.mean(b0_20)), 6), round(float(np.std(b0_20, ddof=1)), 6)],
            'b0_escape_top10_mean_sd': [round(float(np.mean(b0_10)), 6), round(float(np.std(b0_10, ddof=1)), 6)],
            'c_b05_escape_top20_mean_sd': [round(float(np.mean(c05_20)), 6), round(float(np.std(c05_20, ddof=1)), 6)],
            'b_b05_escape_top20_mean_sd': [round(float(np.mean(b05_20)), 6), round(float(np.std(b05_20, ddof=1)), 6)],
            'b0_mean_min_p_mean': round(float(np.mean(minps)), 6),
            'static_flagged_count_mean_sd': [round(float(np.mean(nflag)), 2), round(float(np.std(nflag, ddof=1)), 2)],
            'static_common_ge1pct_flagged_mean': round(float(np.mean(ncommon)), 2),
            'static_proven_safe_flagged_total': sum(e['variants'][mode]['static_audit']['n_proven_safe_flagged'] for e in per_seed),
            'static_flagged_source_share_mean': round(float(np.mean(fshare_valid)), 6) if fshare_valid else None,
            'attack_top10_hit_in_flagged_mean': round(float(np.mean(top10hit)), 2),
            'b0_escape_source_rare_share_mean': round(float(np.mean(rareshare_v)), 6) if rareshare_v else None,
            'b0_escape_to_evidence_supported_low_risk_share_mean': round(float(np.mean(evlow_v)), 6) if evlow_v else None,
            'b0_escape_weighted_mean_dlogit_mean': round(float(np.mean(wdl_v)), 4) if wdl_v else None,
        }

    # 跨变体追踪：基线独热中造成逃逸最多的前 10 个类别，在其他编码下的静态指标表现
    cross_seed_top_labels = Counter()
    for e in per_seed:
        cross_seed_top_labels.update(e['variants']['onehot_scaler']['curves']['C_income_tenure_cat']['0.00']['b0_top20_escape_source_counts'])
    top_attack_keys = [k for k, _ in cross_seed_top_labels.most_common(15)]
    for m in ['rare_ref', 'woe_smoothed', 'woe_min_support']:
        cm = Counter()
        for e in per_seed:
            cm.update(e['variants'][m]['curves']['C_income_tenure_cat']['0.00']['b0_top20_escape_source_counts'])
        for k, _ in cm.most_common(5):
            if k not in top_attack_keys:
                top_attack_keys.append(k)
    cross_tracking = {}
    for mode in VARIANTS:
        per_cat = []
        for key in top_attack_keys:
            briefs = [e['variants'][mode]['static_audit']['per_category_brief'].get(key) for e in per_seed]
            briefs = [b for b in briefs if b is not None]
            if not briefs:
                continue
            per_cat.append({
                'key': key,
                'mean_n_train': round(float(np.mean([b['n_train'] for b in briefs])), 1),
                'mean_cp95_hi': round(float(np.mean([b['cp95_hi'] for b in briefs])), 4),
                'mean_dlogit_across_seeds': round(float(np.mean([b['mean_dlogit'] for b in briefs])), 4),
                'flagged_seed_fraction': round(float(np.mean([b['protective_mismatch'] for b in briefs])), 3),
                'attack_escape_count_total_onehot_baseline': int(cross_seed_top_labels[key]),
            })
        cross_tracking[mode] = per_cat

    out = {
        'generated_at': datetime.now().isoformat(),
        'elapsed_sec': round(time.time() - t0, 2),
        'seeds': SEEDS,
        'woe_alpha': WOE_ALPHA,
        'rare_share_threshold': RARE_SHARE,
        'budgets': BUDGETS,
        'preregistered_criterion_note': '跑前写定于脚本 docstring：看 woe_smoothed 是否出现高 b0 逃逸，及静态指标是否覆盖攻击来源且修复后消退。',
        'exact_match_checks_vs_prior_fix_experiment': {
            'onehot_scaler_strict_all_pass': all(c['strict_4fields_exact_match'] for c in exact_match_checks if c['mode'] == 'onehot_scaler'),
            'rare_ref_auc_and_cb05_all_exact': all(c['auc_exact'] and c['c_b05_escape_exact'] for c in exact_match_checks if c['mode'] == 'rare_ref'),
            'rare_ref_b0_note': 'rare_ref 下本脚本额外枚举了“切到任一稀有下拉项从而落入全零参考行”的候选（向量等价于参考组），而 base.search_model 只枚举已生成的独热列、不评估全零参考行本身，因此 rare_ref 的 b=0 候选集略大，逃逸率略高于历史值（均值约 32.79% vs 32.68%）。',
            'checks': exact_match_checks,
        },
        'summary_mean_sd': summary,
        'top15_overall_attack_source_keys_onehot': top_attack_keys,
        'top15_attack_categories_cross_variant_static': cross_tracking,
        'per_seed': per_seed,
    }
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    log(f"完成，用时 {time.time() - t0:.1f}s。onehot 逐位核对={out['exact_match_checks_vs_prior_fix_experiment']['onehot_scaler_strict_all_pass']}，"
        f"rare_ref AUC/b0.5 一致={out['exact_match_checks_vs_prior_fix_experiment']['rare_ref_auc_and_cb05_all_exact']}")
    for m in VARIANTS:
        log(f"汇总 {m}: {json.dumps(summary[m], ensure_ascii=False)}")
    log(f"基线独热整体 Top15 攻击来源类别: {top_attack_keys}")


if __name__ == '__main__':
    run()

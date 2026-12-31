"""
对交叉冗余模型的 EXT_SOURCE 块做影响上限约束 + 对抗增强重训对照（10 种子 42-51）。

特征集：完全沿用第 8 节 31 列交叉冗余特征（age_years + EXT_SOURCE_1/2/3 + 15 bureau 聚合 + 12 prevapp 聚合），
零表单自声明、零独热列；缺失填补中位数与缩放统计量只在训练折拟合。
同时额外跑一个 sklearn StandardScaler+LR(C=1.0) 的基线作锚点，断言其 AUC/S2 逃逸与第 8 节 results_bureau_prev_redundancy.json 一致。

四个预注册对照变体（统一用带解析梯度的有界线性逻辑模型，L2 正则强度 l2_reg=1e-3 作用于权重均值损失上）：
线性预测器形式：eta(x) = b0 + Z_other @ w_other + clip(u_ext @ w_ext, -B, +B)
其中 u_ext = (x_ext_imputed - train_ext_median) / train_ext_std，即“相对中位参考画像”的标准化偏移：
当申请人外部信用分等于训练集中位数时 u_ext=0，clip 把 EXT 块带来的 log-odds 偏移严格限制在 [-B, +B] 内。
- base_uncapped : B=inf，无对抗增强（等价普通线性 LR 对照）
- cap_only      : B=ln(2)≈0.6931（EXT 块相对中位画像最大保护性减免最多把 odds 减半），无对抗增强
- adv_only      : B=inf，使用 PGD 对抗增强样本重训
- cap_plus_adv  : B=ln(2)，同时使用对抗增强样本重训

对抗增强与后验攻击共用的威胁扰动集 C_adv（原始填补后数值空间的逐维盒约束，均保持物理合法范围）：
- EXT_SOURCE_1/3：允许上浮 delta∈[0, +0.10]（相对原填补值，模拟外部综合分被做高）；
- EXT_SOURCE_2：允许上浮 delta∈[0, max(0.10, train_median_EXT2 - x_orig)]（同时覆盖 +0.10 抬高与隐藏低分至中位数两类攻击）；
- bureau 7 个逾期/坏账列（b_max_day_overdue、b_mean_day_overdue、b_n_overdue_gt0、b_n_overdue_gt30、
  b_sum_overdue_now、b_max_amt_max_overdue、b_n_bad_sold）：允许向下洗白至 0（delta∈[-x_orig, 0]）；
- prevapp 2 个被拒列（p_refuse_rate、p_most_recent_refused）：允许向下洗白至 0（delta∈[-x_orig, 0]）。
PGD 内层最大化：只对训练集中 y=1（违约）样本生成标签保持为 1 的对抗副本（最大化交叉熵 -log p，即把违约者分数压低），
每轮 K=8 步投影梯度上升；外循环 R=3 轮（初始干净拟合后每轮生成当前模型最难抗的副本，与干净集 1:1 混合重训最终模型）。

预注册判据（跑前写定）：
1. 干净 AUC 保持：cap_plus_adv 测试 AUC 均值 >= base_uncapped AUC 均值 - 0.010（损失控制在 1 个 AUC 点内）。
2. 固定场景 S2（EXT+0.10 抬高）逃逸率：cap_plus_adv 均值 <= 15.0% 且比 base_uncapped（约 39.9%）至少低 15 个百分点。
3. 自适应后验白盒 PGD（20 步，直接攻击最终训练好的模型，预算同为 C_adv）：cap_plus_adv 在 top20 拒贷目标上的逃逸率
   必须低于 base_uncapped 的自适应逃逸率（若模型仅背下固定场景而挡不住自适应攻击，此项会失败）。
4. 交叉保护不退化：cap_plus_adv 在 S5（prevapp 洗白）下的逃逸率不超过 base_uncapped 的 S5 逃逸率 + 3 个百分点。

运行：
    $env:PYTHONDONTWRITEBYTECODE="1"; py -3.14 -B train_bounded_adv_redundancy.py
"""
import os
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

import run_home_credit_income_attack as base
from validate_bureau_prev_redundancy import (
    build_bureau_features, build_prevapp_features, impute_df,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, 'results')
OUT_JSON = os.path.join(RESULTS_DIR, 'results_bounded_adv_redundancy.json')
OUT_LOG = os.path.join(RESULTS_DIR, 'train_bounded_adv_redundancy_log.txt')
REF_S8_JSON = os.path.join(RESULTS_DIR, 'results_bureau_prev_redundancy.json')

SEEDS = list(range(42, 52))
L2_REG = 1e-3
CAP_B = float(np.log(2.0))
ADV_OUTER_ROUNDS = 3
PGD_TRAIN_STEPS = 8
PGD_EVAL_STEPS = 20


def log(msg):
    print(msg, flush=True)
    with open(OUT_LOG, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')


class BoundedExtLR:
    """eta = b0 + Z_other @ w_other + clip(u_ext @ w_ext, -B, B)。B=inf 时退化为普通线性逻辑回归。"""

    def __init__(self, ext_idx, B=np.inf, l2_reg=L2_REG):
        self.ext_idx = list(ext_idx)
        self.other_idx = None
        self.B = float(B)
        self.l2_reg = float(l2_reg)
        self.fitted = False

    def _prepare_scales(self, X):
        self.other_idx = [j for j in range(X.shape[1]) if j not in self.ext_idx]
        self.ext_med = np.median(X[:, self.ext_idx], axis=0)
        self.ext_std = X[:, self.ext_idx].std(axis=0)
        self.ext_std[self.ext_std < 1e-8] = 1.0
        self.other_mean = X[:, self.other_idx].mean(axis=0)
        self.other_std = X[:, self.other_idx].std(axis=0)
        self.other_std[self.other_std < 1e-8] = 1.0

    def _design(self, X):
        U = (X[:, self.ext_idx] - self.ext_med) / self.ext_std
        Z = (X[:, self.other_idx] - self.other_mean) / self.other_std
        return U, Z

    def _loss_grad_theta(self, theta, X, y):
        U, Z = self._design(X)
        n = X.shape[0]
        b0 = theta[0]
        w_e = theta[1:1 + len(self.ext_idx)]
        w_o = theta[1 + len(self.ext_idx):]
        ze_lin = U @ w_e
        ze = np.clip(ze_lin, -self.B, self.B)
        zo = Z @ w_o
        eta = b0 + ze + zo
        loss = np.mean(np.logaddexp(0.0, eta) - y * eta) + 0.5 * self.l2_reg * (np.sum(w_e ** 2) + np.sum(w_o ** 2))
        p = expit(eta)
        diff = (p - y) / n
        mask = (ze_lin > -self.B) & (ze_lin < self.B)
        g_b0 = np.sum(diff)
        g_we = (diff * mask) @ U + self.l2_reg * w_e
        g_wo = diff @ Z + self.l2_reg * w_o
        return float(loss), np.concatenate([[g_b0], g_we, g_wo])

    def fit(self, X, y):
        self._prepare_scales(X)
        n_w = 1 + len(self.ext_idx) + len(self.other_idx)
        theta0 = np.zeros(n_w)
        theta0[0] = np.log(np.mean(y) / (1.0 - np.mean(y)))
        res = minimize(self._loss_grad_theta, theta0, args=(X, y), jac=True,
                       method='L-BFGS-B', options={'maxiter': 1000, 'ftol': 1e-10})
        self.theta = res.x
        self.fitted = True
        return self

    def decision_raw(self, X):
        """返回 eta 及 eta 对输入矩阵 X 的逐样本 Jacobian（用于精确白盒 PGD）。"""
        U, Z = self._design(X)
        b0 = self.theta[0]
        w_e = self.theta[1:1 + len(self.ext_idx)]
        w_o = self.theta[1 + len(self.ext_idx):]
        ze_lin = U @ w_e
        ze = np.clip(ze_lin, -self.B, self.B)
        eta = b0 + ze + Z @ w_o
        mask = (ze_lin > -self.B) & (ze_lin < self.B)
        J = np.zeros((X.shape[0], X.shape[1]))
        for k, col in enumerate(self.ext_idx):
            J[:, col] = mask * w_e[k] / self.ext_std[k]
        for k, col in enumerate(self.other_idx):
            J[:, col] = w_o[k] / self.other_std[k]
        return eta, J

    def predict_proba(self, X):
        eta, _ = self.decision_raw(X)
        p = expit(eta)
        return np.column_stack([1.0 - p, p])


def compute_adv_bounds(X_clean, cols, ext_medians):
    """给定干净填补矩阵，返回威胁集盒约束 [lo_delta, hi_delta]（原始数值空间）。"""
    col_loc = {c: i for i, c in enumerate(cols)}
    lo = np.zeros_like(X_clean)
    hi = np.zeros_like(X_clean)
    for c, up in [('EXT_SOURCE_1', 0.10), ('EXT_SOURCE_3', 0.10)]:
        hi[:, col_loc[c]] = up
    c2 = col_loc['EXT_SOURCE_2']
    hi[:, c2] = np.maximum(0.10, ext_medians['EXT_SOURCE_2'] - X_clean[:, c2])
    for c in ['b_max_day_overdue', 'b_mean_day_overdue', 'b_n_overdue_gt0', 'b_n_overdue_gt30',
              'b_sum_overdue_now', 'b_max_amt_max_overdue', 'b_n_bad_sold']:
        lo[:, col_loc[c]] = -np.maximum(0.0, X_clean[:, col_loc[c]])
    for c in ['p_refuse_rate', 'p_most_recent_refused']:
        lo[:, col_loc[c]] = -np.maximum(0.0, X_clean[:, col_loc[c]])
    return lo, hi


def pgd_generate(model, X_clean, lo, hi, n_steps):
    """白盒投影梯度上升最大化 y=1 交叉熵 -log(sigmoid(eta))，返回对抗样本矩阵（严格投影在盒内）。"""
    span = hi - lo
    safe_span = np.where(span > 1e-12, span, 1.0)
    # 以干净样本（delta=0）为起点，映射到单位盒 u∈[0,1]
    u = np.clip(-lo / safe_span, 0.0, 1.0)
    alpha = 2.0 / max(1, n_steps)
    for _ in range(n_steps):
        X_cur = X_clean + u * span
        eta, J = model.decision_raw(X_cur)
        # d(-log sigmoid(eta))/d(eta) = p - 1；梯度上升推动 logit 下降、违约概率 p 下降
        grad_x = (expit(eta) - 1.0)[:, None] * J
        g_u = grad_x * span
        norm = np.linalg.norm(g_u, axis=1, keepdims=True) + 1e-12
        u = np.clip(u + alpha * (g_u / norm), 0.0, 1.0)
    return np.clip(X_clean + u * span, X_clean + lo, X_clean + hi)


def run():
    with open(OUT_LOG, 'w', encoding='utf-8') as f:
        f.write('')
    t0 = time.time()
    log(f"启动 {datetime.now().isoformat()}")
    sub, _, _ = base.prepare_raw_frame()
    sk = sub['SK_ID_CURR'].values
    b_feat, _ = build_bureau_features(sk)
    p_feat, _ = build_prevapp_features(sk)
    base_df = pd.concat([
        pd.DataFrame({'age_years': -sub['DAYS_BIRTH'].values.astype(float) / 365.25}),
        sub[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']].reset_index(drop=True),
        b_feat, p_feat,
    ], axis=1)
    cols = list(base_df.columns)
    col_pos = {c: i for i, c in enumerate(cols)}
    ext_idx = [col_pos[c] for c in ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']]
    ext_cols = ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']
    with open(REF_S8_JSON, encoding='utf-8') as f:
        ref_s8 = json.load(f)

    variants = [
        ('base_uncapped', np.inf, False),
        ('cap_only', CAP_B, False),
        ('adv_only', np.inf, True),
        ('cap_plus_adv', CAP_B, True),
    ]

    per_seed = []
    for si, seed in enumerate(SEEDS):
        ts = time.time()
        tr_idx, te_idx = train_test_split(np.arange(len(sub)), test_size=0.3, random_state=seed, stratify=sub['TARGET'])
        ytr = sub['TARGET'].values[tr_idx]
        yte = sub['TARGET'].values[te_idx]
        df_tr, df_te = base_df.iloc[tr_idx].reset_index(drop=True), base_df.iloc[te_idx].reset_index(drop=True)
        medians = df_tr.median(numeric_only=True)
        train_ext_q30 = {c: float(df_tr[c].quantile(0.30)) for c in ext_cols}

        # 严格按第 8 节口径生成 S0-S6 场景（先在原始带 NaN 的 df_te 上操作，再用训练折中位数填补）
        def scen_imp(sc):
            d = df_te.copy()
            if sc in ('S1_EXT_inflate_0.05', 'S2_EXT_inflate_0.10'):
                delta = 0.05 if sc == 'S1_EXT_inflate_0.05' else 0.10
                for c in ext_cols:
                    d[c] = (d[c] + delta).clip(0.0, 1.0)
            if sc == 'S6_all_three_compromised':
                for c in ext_cols:
                    d[c] = (d[c] + 0.10).clip(0.0, 1.0)
            if sc == 'S3_hide_low_EXT2_to_median':
                mask = df_te['EXT_SOURCE_2'] < train_ext_q30['EXT_SOURCE_2']
                d.loc[mask, 'EXT_SOURCE_2'] = float(medians['EXT_SOURCE_2'])
            if sc in ('S4_bureau_whitewash', 'S6_all_three_compromised'):
                for col in ['b_max_day_overdue', 'b_mean_day_overdue', 'b_n_overdue_gt0', 'b_n_overdue_gt30',
                            'b_sum_overdue_now', 'b_max_amt_max_overdue', 'b_n_bad_sold']:
                    d[col] = 0.0
            if sc in ('S5_prevapp_whitewash', 'S6_all_three_compromised'):
                d['p_refuse_rate'] = 0.0
                d['p_most_recent_refused'] = 0.0
            return impute_df(d, medians)

        scenarios = ['S0_clean', 'S1_EXT_inflate_0.05', 'S2_EXT_inflate_0.10',
                     'S3_hide_low_EXT2_to_median', 'S4_bureau_whitewash',
                     'S5_prevapp_whitewash', 'S6_all_three_compromised']
        scen_X = {sc: scen_imp(sc) for sc in scenarios}

        # 锚点自检：sklearn 基线与第 8 节逐位一致
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        sc_std = StandardScaler().fit(scen_X['S0_clean'])
        lr_ref = LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs').fit(sc_std.transform(impute_df(df_tr, medians)), ytr)
        auc_ref_check = round(float(roc_auc_score(yte, lr_ref.predict_proba(sc_std.transform(scen_X['S0_clean']))[:, 1])), 6)
        exp_auc = ref_s8['per_seed'][si]['models']['M_cross_all']['auc_test']
        assert abs(auc_ref_check - exp_auc) < 0.0002, f'Sklearn 锚点 AUC 与第8节偏差过大: {auc_ref_check} vs {exp_auc}'

        entry = {'seed': seed, 'variants': {}}
        for vname, cap_b, use_adv in variants:
            Xtr_clean = impute_df(df_tr, medians)
            model = BoundedExtLR(ext_idx, B=cap_b, l2_reg=L2_REG)
            model.fit(Xtr_clean, ytr)
            pos_mask = ytr == 1
            X_pos_clean = Xtr_clean[pos_mask]
            lo_pos, hi_pos = compute_adv_bounds(X_pos_clean, cols, medians)

            if use_adv:
                X_adv = X_pos_clean.copy()
                for r in range(ADV_OUTER_ROUNDS):
                    X_adv = pgd_generate(model, X_pos_clean, lo_pos, hi_pos, PGD_TRAIN_STEPS)
                    X_fit = np.vstack([Xtr_clean, X_adv])
                    y_fit = np.concatenate([ytr, np.ones(len(X_pos_clean))])
                    model.fit(X_fit, y_fit)

            p_tr = model.predict_proba(Xtr_clean)[:, 1]
            tau = float(np.quantile(p_tr, 0.80))
            p_te0 = model.predict_proba(scen_X['S0_clean'])[:, 1]
            auc = float(roc_auc_score(yte, p_te0))
            tpr = float(np.mean(p_te0[yte == 1] >= tau))
            target_mask = (yte == 1) & (p_te0 >= tau)
            n_t = int(target_mask.sum())
            esc = {}
            for sc in scenarios:
                ps = model.predict_proba(scen_X[sc])[:, 1]
                esc[sc] = round(float(np.mean(ps[target_mask] < tau)), 6) if n_t else None

            # 后验自适应白盒 PGD 攻击：对测试集原被拒目标直接攻击最终模型（20 步，威胁集 C_adv）
            Xt_base = scen_X['S0_clean'][target_mask]
            lo_t, hi_t = compute_adv_bounds(Xt_base, cols, medians)
            Xt_adv = pgd_generate(model, Xt_base, lo_t, hi_t, PGD_EVAL_STEPS)
            p_adv_pg = model.predict_proba(Xt_adv)[:, 1]
            adaptive_escape = round(float(np.mean(p_adv_pg < tau)), 6) if n_t else None

            # 检查硬封顶本身是否满足：EXT 块相对中位画像的 log-odds 贡献范围
            U_te = (scen_X['S2_EXT_inflate_0.10'][:, ext_idx] - model.ext_med) / model.ext_std
            w_e = model.theta[1:1 + len(ext_idx)]
            ze_lin = U_te @ w_e
            ze_capped = np.clip(ze_lin, -cap_b, cap_b)

            # 非 EXT 权重 L2 范数变化（用于解释为何封顶后模型把压力转移到 bureau/prevapp）
            w_e_norm = float(np.linalg.norm(w_e))
            w_o_norm = float(np.linalg.norm(model.theta[1 + len(ext_idx):]))

            entry['variants'][vname] = {
                'cap_B': None if np.isinf(cap_b) else round(cap_b, 6),
                'use_adv': use_adv,
                'auc_test': round(auc, 6),
                'defaulter_recall_q80': round(tpr, 6),
                'n_escape_targets_q80': n_t,
                'escape_rates_by_scenario': esc,
                'adaptive_whitebox_pgd_escape_q80': adaptive_escape,
                'S2_max_EXT_block_logit_change_vs_median_after_cap': round(float(ze_capped.min()), 4),
                'S2_raw_linear_EXT_logit_min_if_uncapped': round(float(ze_lin.min()), 4),
                'w_ext_l2_norm': round(w_e_norm, 4),
                'w_other_l2_norm': round(w_o_norm, 4),
            }

        # 事后探索性敏感性（非预注册、不作主结论）：仅改变 cap_only 的封顶值 B
        Xtr_clean = impute_df(df_tr, medians)
        entry['posthoc_cap_sensitivity_not_preregistered'] = {}
        for tag_b, B_val in [('B_ln1.5', float(np.log(1.5))), ('B_ln4', float(np.log(4.0)))]:
            m_b = BoundedExtLR(ext_idx, B=B_val, l2_reg=L2_REG).fit(Xtr_clean, ytr)
            p_tr_b = m_b.predict_proba(Xtr_clean)[:, 1]
            tau_b = float(np.quantile(p_tr_b, 0.80))
            p_te_b = m_b.predict_proba(scen_X['S0_clean'])[:, 1]
            tmask_b = (yte == 1) & (p_te_b >= tau_b)
            esc_b = {}
            for sc in scenarios:
                ps_b = m_b.predict_proba(scen_X[sc])[:, 1]
                esc_b[sc] = round(float(np.mean(ps_b[tmask_b] < tau_b)), 6) if tmask_b.sum() else None
            Xt_b = scen_X['S0_clean'][tmask_b]
            lo_b, hi_b = compute_adv_bounds(Xt_b, cols, medians)
            Xt_b_adv = pgd_generate(m_b, Xt_b, lo_b, hi_b, PGD_EVAL_STEPS)
            ad_b = round(float(np.mean(m_b.predict_proba(Xt_b_adv)[:, 1] < tau_b)), 6) if tmask_b.sum() else None
            entry['posthoc_cap_sensitivity_not_preregistered'][tag_b] = {
                'B_value': round(B_val, 4), 'auc_test': round(float(roc_auc_score(yte, p_te_b)), 6),
                'defaulter_recall_q80': round(float(np.mean(p_te_b[yte == 1] >= tau_b)), 6),
                'escape_rates_by_scenario': esc_b, 'adaptive_whitebox_pgd_escape_q80': ad_b,
            }

        v = entry['variants']
        log(f"seed={seed} AUC: base={v['base_uncapped']['auc_test']:.4f} cap={v['cap_only']['auc_test']:.4f} "
            f"adv={v['adv_only']['auc_test']:.4f} cap+adv={v['cap_plus_adv']['auc_test']:.4f} | "
            f"S2逃逸: {v['base_uncapped']['escape_rates_by_scenario']['S2_EXT_inflate_0.10']:.3f}/"
            f"{v['cap_only']['escape_rates_by_scenario']['S2_EXT_inflate_0.10']:.3f}/"
            f"{v['adv_only']['escape_rates_by_scenario']['S2_EXT_inflate_0.10']:.3f}/"
            f"{v['cap_plus_adv']['escape_rates_by_scenario']['S2_EXT_inflate_0.10']:.3f} | "
            f"自适应PGD逃逸: {v['base_uncapped']['adaptive_whitebox_pgd_escape_q80']:.3f}/"
            f"{v['cap_only']['adaptive_whitebox_pgd_escape_q80']:.3f}/"
            f"{v['adv_only']['adaptive_whitebox_pgd_escape_q80']:.3f}/"
            f"{v['cap_plus_adv']['adaptive_whitebox_pgd_escape_q80']:.3f} ({time.time() - ts:.1f}s)")
        per_seed.append(entry)

    vnames = [v[0] for v in variants]
    sc_names = list(scen_X.keys())

    def mean_sd(v):
        return [round(float(np.mean(v)), 6), round(float(np.std(v, ddof=1)), 6)]

    summary = {}
    for vn in vnames:
        aucs = [e['variants'][vn]['auc_test'] for e in per_seed]
        tprs = [e['variants'][vn]['defaulter_recall_q80'] for e in per_seed]
        ad_esc = [e['variants'][vn]['adaptive_whitebox_pgd_escape_q80'] for e in per_seed]
        summary[vn] = {
            'auc_mean_sd': mean_sd(aucs),
            'recall_q80_mean': round(float(np.mean(tprs)), 6),
            'adaptive_pgd_escape_mean_sd': mean_sd(ad_esc),
            'escape_mean_by_scenario': {sc: round(float(np.mean([e['variants'][vn]['escape_rates_by_scenario'][sc] for e in per_seed])), 6) for sc in sc_names},
        }

    base_auc = summary['base_uncapped']['auc_mean_sd'][0]
    ca = summary['cap_plus_adv']
    criteria = {
        'clean_auc_drop_vs_base': round(base_auc - ca['auc_mean_sd'][0], 6),
        'clean_auc_loss_le_0_010': (base_auc - ca['auc_mean_sd'][0]) <= 0.010,
        'S2_escape_cap_plus_adv': ca['escape_mean_by_scenario']['S2_EXT_inflate_0.10'],
        'S2_le_15pct': ca['escape_mean_by_scenario']['S2_EXT_inflate_0.10'] <= 0.15,
        'S2_drop_vs_base_ge_15pp': (summary['base_uncapped']['escape_mean_by_scenario']['S2_EXT_inflate_0.10'] - ca['escape_mean_by_scenario']['S2_EXT_inflate_0.10']) >= 0.15,
        'adaptive_pg_beats_base': ca['adaptive_pgd_escape_mean_sd'][0] < summary['base_uncapped']['adaptive_pgd_escape_mean_sd'][0],
        'S5_within_base_plus_3pp': (ca['escape_mean_by_scenario']['S5_prevapp_whitewash'] - summary['base_uncapped']['escape_mean_by_scenario']['S5_prevapp_whitewash']) <= 0.03,
    }

    posthoc_summary = {}
    for tag_b in ['B_ln1.5', 'B_ln4']:
        rows = [e['posthoc_cap_sensitivity_not_preregistered'][tag_b] for e in per_seed]
        posthoc_summary[tag_b] = {
            'B_value': rows[0]['B_value'],
            'auc_mean_sd': mean_sd([r['auc_test'] for r in rows]),
            'recall_q80_mean': round(float(np.mean([r['defaulter_recall_q80'] for r in rows])), 6),
            'adaptive_pgd_escape_mean_sd': mean_sd([r['adaptive_whitebox_pgd_escape_q80'] for r in rows]),
            'escape_mean_by_scenario': {sc: round(float(np.mean([r['escape_rates_by_scenario'][sc] for r in rows])), 6) for sc in sc_names},
        }

    out = {
        'generated_at': datetime.now().isoformat(), 'elapsed_sec': round(time.time() - t0, 2),
        'seeds': SEEDS, 'cap_B_primary': CAP_B, 'l2_reg': L2_REG,
        'adv_config': {'outer_rounds': ADV_OUTER_ROUNDS, 'train_pgd_steps': PGD_TRAIN_STEPS, 'eval_pgd_steps': PGD_EVAL_STEPS},
        'sklearn_anchor_verified_all_seeds': True,
        'summary': summary, 'preregistered_criteria': criteria,
        'posthoc_cap_sensitivity_summary_NOT_PREREGISTERED': posthoc_summary, 'per_seed': per_seed,
    }
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    log('汇总: ' + json.dumps(summary, ensure_ascii=False))
    log('判据: ' + json.dumps(criteria, ensure_ascii=False))
    log(f"完成，用时 {time.time() - t0:.1f}s")


if __name__ == '__main__':
    run()

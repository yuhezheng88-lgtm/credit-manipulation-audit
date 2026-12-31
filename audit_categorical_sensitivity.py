"""
离线体检脚本：类别证据-敏感度静态失配审计（不读取攻击搜索结果）。

核心思想：对自报类别组中的每个可选类别 c，只使用
  (1) 训练集标签与类别频次 (n_c, k_c) 计算违约率的 Clopper-Pearson 95% 置信区间；
  (2) 训练好的模型在一组代表性参考样本上切到类别 c 后的平均 log-odds（线性预测值）变化；
来判断模型赋予该类别的“降风险幅度”是否超出了统计证据所能支持的范围。

判据（预先固定，不随攻击结果调整）：
- evidence_supports_lower_default = (CP 95% 区间上限 hi_95 < 全局违约率 p0)，
  即“该类别的真实违约率低于总体均值”在 95% 置信下得到支持。
- 若 hi_95 >= p0（不能证明比平均风险更低），但切到该类别却使模型平均 log-odds 下降超过 ln(2)，
  则标记为保护性失配（protective_mismatch=True）。
- 对 ORGANIZATION_TYPE='XNA'（退休/未就业哨兵），因威胁模型禁止非退休者切入或退休者切离 XNA，
  不作为攻击目标类别参与失配标记（eligible_target=False）。

单独运行（seed=42 基线独热模型演示）：
    $env:PYTHONDONTWRITEBYTECODE="1"; py -3.14 -B audit_categorical_sensitivity.py
"""
import math

import numpy as np
from scipy.stats import beta


def clopper_pearson(k, n, alpha=0.05):
    if n <= 0:
        return (0.0, 1.0, 1.0)
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    hi_1s = 1.0 if k == n else float(beta.ppf(1 - alpha, k + 1, n - k))
    return lo, hi, hi_1s


def model_logit(model, X):
    """ScorecardModel 或 sklearn LogisticRegression 的精确线性预测值（log-odds）。"""
    if hasattr(model, 'scaler') and model.scaler is not None and hasattr(model, 'model'):
        return model.model.decision_function(model.scaler.transform(X))
    return model.decision_function(X)


def audit_categories(model, X_ref, orig_labels_ref, group_cols, group_vector_fn,
                     train_counts, p0_global, log_odds_drop_threshold=math.log(2.0),
                     ineligible_labels=None):
    """
    参数：
      X_ref: 代表性参考矩阵（如训练集前若干行，不依赖测试标签或攻击输出）。
      orig_labels_ref: dict group -> 长度 len(X_ref) 的原类别字符串数组。
      group_cols: dict group -> 该组在矩阵中的列索引列表。
      group_vector_fn: fn(group, label) -> 长度为 len(group_cols[group]) 的特征向量。
      train_counts: dict group -> dict label -> (n, k)。
      p0_global: 训练集全局违约率。
      ineligible_labels: dict group -> set(不作为攻击目标评估的类别，如 {'XNA'})。
    """
    logit0 = model_logit(model, X_ref)
    ineligible_labels = ineligible_labels or {}
    threshold = -abs(log_odds_drop_threshold)
    records = []
    for g, label_stats in train_counts.items():
        cols = group_cols[g]
        orig_arr = orig_labels_ref[g]
        for lab in sorted(label_stats.keys()):
            n, k = label_stats[lab]
            lo, hi, hi_1s = clopper_pearson(k, n)
            eligible = lab not in ineligible_labels.get(g, set())
            mask = orig_arr != lab
            if mask.sum() > 0:
                X_new = X_ref[mask].copy()
                X_new[:, cols] = group_vector_fn(g, lab)[None, :]
                dl = model_logit(model, X_new) - logit0[mask]
                mean_dl = float(np.mean(dl))
                median_dl = float(np.median(dl))
                frac_drop = float(np.mean(dl < threshold))
            else:
                mean_dl, median_dl, frac_drop = 0.0, 0.0, 0.0
            evidence_lower = bool(hi < p0_global)
            flag = bool(eligible and (not evidence_lower) and (mean_dl < threshold))
            records.append({
                'group': g,
                'label': lab,
                'key': f'{g}->{lab}',
                'n_train': int(n),
                'k_train': int(k),
                'share_train': float(n / sum(v[0] for v in label_stats.values())),
                'cp95_lo': round(lo, 6),
                'cp95_hi': round(hi, 6),
                'cp95_upper_1s': round(hi_1s, 6),
                'evidence_supports_lower_default': evidence_lower,
                'mean_dlogit': round(mean_dl, 6),
                'median_dlogit': round(median_dl, 6),
                'frac_logit_drop_gt_ln2': round(frac_drop, 6),
                'eligible_target': eligible,
                'protective_mismatch': flag,
            })
    return records


if __name__ == '__main__':
    import run_home_credit_income_attack as base
    from sklearn.model_selection import train_test_split

    sub, vocabs_full, _ = base.prepare_raw_frame()
    tr, _ = train_test_split(sub, test_size=0.3, random_state=42, stratify=sub['TARGET'])
    tr = tr.reset_index(drop=True)
    builder = base.MatrixBuilder(tr, vocabs_full)
    Xtr = builder.build(tr)
    model = base.make_models(42, builder.feature_names)[0]
    model.fit(Xtr, tr['TARGET'].values)
    p0 = float(tr['TARGET'].mean())
    counts = {}
    for g in base.ATTACK_CAT_COLS:
        s = tr[g].astype(str)
        vc = s.value_counts()
        vk = tr.loc[s == s, 'TARGET'].groupby(s).sum()
        counts[g] = {lab: (int(vc.get(lab, 0)), int(vk.get(lab, 0))) for lab in vocabs_full[g]}

    def gv(g, lab):
        v = np.zeros(len(vocabs_full[g]))
        v[vocabs_full[g].index(lab)] = 1.0
        return v

    recs = audit_categories(
        model, Xtr[:4000], {g: tr[g].astype(str).values[:4000] for g in base.ATTACK_CAT_COLS},
        builder.groups, gv, counts, p0, ineligible_labels={'ORGANIZATION_TYPE': {'XNA'}},
    )
    flagged = [r for r in recs if r['protective_mismatch']]
    print(f"seed=42 基线独热：共审计 {len(recs)} 个类别，静态失配标记 {len(flagged)} 个")
    for r in sorted(flagged, key=lambda x: x['mean_dlogit'])[:15]:
        print(f"  {r['key']}: n={r['n_train']} k={r['k_train']} CP95=[{r['cp95_lo']},{r['cp95_hi']}] "
              f"mean_dlogit={r['mean_dlogit']}")

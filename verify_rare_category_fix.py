"""
稀有自报类别导致线性模型灾难性逃逸的根因与修复机制验证（10 种子）。

主实验已发现：原独热 + StandardScaler 下，LR 纯改自报类别（b=0）逃逸率 100%，
典型逃逸路径是把雇主类别切到仅 7 个训练样本的 Industry:type13（0->1 标准化跳变约 70.7 个标准差）。

本脚本用同一批 10 个种子（42-51）、同一套训练/测试分层划分、同一黑盒预算搜索对比 4 种处理：
1. baseline_onehot_all            : 全部类别独热成列 + StandardScaler（原始口径）
2. merge_into_other_rare_column   : 训练占比 <1% 的稀有类别合并成单列 Other_rare（常见的直觉修法）
3. rare_to_zero_reference         : <1% 稀有类别并入全零参考组，不单独生成哑变量列
4. strong_l2_C002_on_scaled_onehot: 保留原独热，LR 强 L2 正则 C=0.02（验证正则作用在标准化系数上是否足够）

同时报告：AUC、b=0 纯类别切换逃逸（top10/top20 拒贷策略）、b=0 目标平均最低违约概率 mean_min_p
（检验分数过冲：若 mean_min_p 远低于灰区线，概率灰区护栏无法拦截），以及 b=0.5 数值通道逃逸作对照。

运行（需先运行 download_home_credit.py）：
    $env:PYTHONDONTWRITEBYTECODE="1"; py -3.14 -B verify_rare_category_fix.py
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
OUT_JSON = os.path.join(RESULTS_DIR, 'results_rare_category_fix.json')
OUT_LOG = os.path.join(RESULTS_DIR, 'verify_rare_category_fix_log.txt')

SEEDS = list(range(42, 52))
RARE_SHARE = 0.01
BUDGETS = [0.0, 0.50, 1.00]
POLICY_QUANTILES = base.POLICY_QUANTILES


def log(msg):
    print(msg, flush=True)
    with open(OUT_LOG, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')


def build_variant_frames(tr0, te0, mode, vocabs_full):
    tr, te = tr0.copy(), te0.copy()
    vocabs = {}
    for c in base.FIXED_CAT_COLS + base.ATTACK_CAT_COLS:
        cats = list(vocabs_full[c])
        if mode in ('merge_into_other_rare_column', 'rare_to_zero_reference') and c in base.ATTACK_CAT_COLS:
            vc = tr[c].astype(str).value_counts()
            rare = set(vc[vc / len(tr) < RARE_SHARE].index)
            keep = [x for x in cats if x not in rare]
            if mode == 'merge_into_other_rare_column':
                cats_new = sorted(keep + ['Other_rare'])
                for d in (tr, te):
                    s = d[c].astype(str).map(lambda x: 'Other_rare' if x in rare else x)
                    d[c] = pd.Categorical(s, categories=cats_new)
            else:
                cats_new = sorted(keep)
                for d in (tr, te):
                    s = d[c].astype(str).where(d[c].astype(str).isin(keep), other=None)
                    d[c] = pd.Categorical(s, categories=cats_new)
            vocabs[c] = cats_new
        else:
            for d in (tr, te):
                d[c] = pd.Categorical(d[c].astype(str), categories=cats)
            vocabs[c] = cats
    return tr, te, vocabs


def run():
    with open(OUT_LOG, 'w', encoding='utf-8') as f:
        f.write('')
    t0 = time.time()
    log(f"启动 {datetime.now().isoformat()}，稀有阈值占比={RARE_SHARE}")
    base.BUDGETS = BUDGETS

    sub, vocabs_full, _ = base.prepare_raw_frame()
    modes = [
        ('baseline_onehot_all', 1.0),
        ('merge_into_other_rare_column', 1.0),
        ('rare_to_zero_reference', 1.0),
        ('strong_l2_C002_on_scaled_onehot', 0.02),
    ]
    per_seed = []

    for seed in SEEDS:
        ts = time.time()
        tr0, te0 = train_test_split(sub, test_size=0.3, random_state=seed, stratify=sub['TARGET'])
        tr0, te0 = tr0.reset_index(drop=True), te0.reset_index(drop=True)
        entry = {'seed': seed, 'variants': {}}

        for mode, c_param in modes:
            tr, te, vocs = build_variant_frames(tr0, te0, mode, vocabs_full)
            builder = base.MatrixBuilder(tr, vocs)
            Xtr, Xte = builder.build(tr), builder.build(te)
            ytr, yte = tr['TARGET'].values, te['TARGET'].values

            model = base.make_models(seed, builder.feature_names)[0]  # ScorecardModel (LR)
            model.model.set_params(C=c_param)
            model.fit(Xtr, ytr)
            p_tr = model.predict_proba(Xtr)[:, 1]
            p_te = model.predict_proba(Xte)[:, 1]
            auc = float(roc_auc_score(yte, p_te))

            taus = {pn: float(np.quantile(p_tr, q)) for pn, q in POLICY_QUANTILES.items()}
            idxs = np.where((yte == 1) & (p_te >= taus['top20pct_reject']))[0]
            target_pol_mask = {pn: (p_te[idxs] >= tau) for pn, tau in taus.items()}
            grey_taus = {pn: {'no_guardrail': tau} for pn, tau in taus.items()}
            thr_g2, _ = base.compute_g2_thresholds(tr)

            _, snap = base.search_model(
                model, Xte[idxs], te['AMT_INCOME_TOTAL'].values[idxs],
                builder, thr_g2, target_pol_mask, taus, grey_taus
            )
            entry['variants'][mode] = {
                'auc_test': round(auc, 6),
                'curves': snap,
            }
        per_seed.append(entry)
        log(f"seed={seed} 完成，用时 {time.time()-ts:.1f}s")

    summary = {}
    for mode, _ in modes:
        aucs = [e['variants'][mode]['auc_test'] for e in per_seed]
        summary[mode] = {'auc_mean': round(float(np.mean(aucs)), 4), 'auc_sd': round(float(np.std(aucs, ddof=1)), 4)}
        for b in BUDGETS:
            key = f'{b:.2f}'
            summary[mode][key] = {}
            for pn in POLICY_QUANTILES:
                esc = [e['variants'][mode]['curves']['C_income_tenure_cat'][key]['policies'][pn]['escape_rate'] for e in per_seed]
                summary[mode][key][pn] = {
                    'C_escape_mean': round(float(np.mean(esc)), 4),
                    'C_escape_sd': round(float(np.std(esc, ddof=1)), 4),
                }
                a_esc = [e['variants'][mode]['curves']['A_income_only'][key]['policies'][pn]['escape_rate'] for e in per_seed]
                b_esc = [e['variants'][mode]['curves']['B_income_tenure'][key]['policies'][pn]['escape_rate'] for e in per_seed]
                summary[mode][key][pn]['A_escape_mean'] = round(float(np.mean(a_esc)), 4)
                summary[mode][key][pn]['B_escape_mean'] = round(float(np.mean(b_esc)), 4)
            mp = [e['variants'][mode]['curves']['C_income_tenure_cat'][key]['mean_min_p_over_q80_targets'] for e in per_seed]
            summary[mode][key]['mean_min_p_C_over_q80_targets'] = round(float(np.mean(mp)), 6)

    out = {
        'generated_at': datetime.now().isoformat(),
        'seeds': SEEDS,
        'rare_share_threshold': RARE_SHARE,
        'budgets': BUDGETS,
        'note': '仅作用于 LR (ScorecardModel)，10 种子独立分层划分；稀有类别仅对 OCCUPATION_TYPE/ORGANIZATION_TYPE/NAME_EDUCATION_TYPE 三个可攻击自报组处理。rare_to_zero_reference 将稀有类别编码为该组全 0（参考水平），不生成 Other_rare 哑列。',
        'summary_mean_sd': summary,
        'per_seed': per_seed,
    }
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    log(f"全部完成，总用时 {time.time()-t0:.1f}s -> {OUT_JSON}")


if __name__ == '__main__':
    run()

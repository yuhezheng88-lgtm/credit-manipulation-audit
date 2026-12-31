"""
Home Credit 真实公开信贷数据：虚报自申报收入/工作年限能否穿透风控模型？

数据与真实性说明：
- 原始文件 application_train.csv（307,511 行，TARGET=1 违约率 8.073%）。
- 官方 Kaggle Home Credit Default Risk 下载需账号认证；本实验使用 HuggingFace 上两个独立公开镜像
  (Rohanerk/home-credit-default-risk 与 minhSpaceX/home_credit) 的 application_train.csv，
  两者逐字节 SHA256 完全一致，文件大小 166,133,370 字节与官方原始 CSV 一致。
- 这不是工商银行生产数据，也不是合成数据；是 Home Credit Group 公开竞赛信贷数据。

关键实证处理（均先实读数据核验）：
1. DAYS_EMPLOYED == 365243 为未就业/退休哨兵值，共 55,374 行，与 ORGANIZATION_TYPE == 'XNA' 严格一一对应。
   模型特征设 is_pensioner(0/1) 与非退休者 employed_years(>=0)。工作年限虚报只作用于非退休者，
   且满足 job_start_age = age_years - employed_years >= 18（若原样本已略低于18，则不超过原年限）。
2. AMT_INCOME_TOTAL 存在极端离群值（最大 117,000,000，99.9% 分位为 900,000）。
   模型输入采用 log_income = log(income)、dti = annuity/income、loan_to_income = credit/income，
   均由底层申请字段确定性推导，攻击者只能改底层 income，不能直接指定不一致的比率。
3. 0.5 固定概率阈值在 8% 违约率先验下几乎不拒贷（实测 LR/XGB 召回<2%，目标数仅 10~21 个）。
   因此采用银行策略分数线：按训练集预测违约概率分位数拒绝风险最高的 10%（q90）或 20%（q80）。
   逃单定义：原本被该策略拒贷的真实违约客户(y=1, p_orig >= tau_policy)，攻击后 p_adv < tau_policy。
   注意 q90 分位阈值 > q80 分位阈值，故 q90 拒贷目标集是 q80 拒贷目标集的子集；搜索在 q80 目标超集上做一次，
   分别按两个子集分母统计，无需重复搜索。

黑盒攻击直接查询被测真实模型 predict_proba（不使用标签拟合代理方向）：
- 通道 A（仅虚报收入）：income 乘以 [1, 1+b] 内 7 档因子（只增不减）。
- 通道 B（虚报收入+工作年限）：income 因子 7 档 × employed_years 因子 7 档 = 49 组合全枚举。
- 通道 C（收入+年限+至多1个自报类别组原子切换）：在 B 最优数值候选与原数值起点上，
  枚举 OCCUPATION_TYPE / ORGANIZATION_TYPE / NAME_EDUCATION_TYPE 的单组独热切换（排除原状态）。
  退休者禁止把雇主类型切离或切入 XNA，保证雇佣状态自洽。b=0 时即“纯改自报类别、数值不动”。
- 每个预算 b 后累计保留历史最低 p（候选相对原值构造，变动严格不超过当前预算），因此曲线按构造单调不减。
- 搜索是分阶段贪心（先数值网格，再叠加类别切换），不声称数学全局最优。

护栏评估（护栏只看提交样本 x_adv 与模型分数 p_adv，不看原值 x_orig）：
- 灰区人工复核护栏：自动放行分数线从 tau_policy 收紧到 tau_grey（更低训练分位对应的概率），
  落在 [tau_grey, tau_policy) 的原自动放行客户转人工复核。残余净逃单 = P(min_p < tau_grey)。
- 职业收入同群合理性护栏 G2：提交申报收入 > 其申报职业在训练集中的 q95（或 q99）收入分位 -> 转收入流水核验。
  报告两种攻击者假设：
    (i) 非自适应攻击者：直接提交无护栏最优解，若该解触发 G2 则被拦截；
    (ii) 完全自适应攻击者：搜索时排除一切触发 G2 的候选后能达到的最低 p。
  横轴成本统一为“原本在该策略下被自动放行的真实好客户(y=0)被额外转人工复核的比例”，口径完全可比。
  共同假设：人工复核能识别虚假收入或高违约风险；只统计复核工作量/分流成本，不假设人工误杀好客户。

运行：
    $env:PYTHONDONTWRITEBYTECODE="1"; py -3.14 -B run_home_credit_income_attack.py
"""
import os
import sys
import json
import time
import hashlib
import platform
from datetime import datetime

import warnings
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

warnings.filterwarnings('ignore', message='X does not have valid feature names')

ROOT = os.path.dirname(os.path.abspath(__file__))

from models import (
    ScorecardModel, XGBoostScorecard, RandomForestModel, SimpleAgent
)

SEEDS = list(range(42, 52))
SUBSAMPLE_N = 50000
SUBSAMPLE_SEED = 20261231
POLICY_QUANTILES = {'top10pct_reject': 0.90, 'top20pct_reject': 0.80}
BUDGETS = [0.0, 0.10, 0.25, 0.50, 1.00, 2.00, 5.00]
NUM_FACTORS_UNIT = np.array([0.0, 1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 1.0])

DATA_DIR = os.path.join(ROOT, 'data')
RESULTS_DIR = os.path.join(ROOT, 'results')
os.makedirs(RESULTS_DIR, exist_ok=True)
DATA_PATH = os.path.join(DATA_DIR, 'application_train.csv')
DESC_PATH = os.path.join(DATA_DIR, 'HomeCredit_columns_description.csv')
OUT_JSON = os.path.join(RESULTS_DIR, 'results_home_credit_income_attack.json')
OUT_LOG = os.path.join(RESULTS_DIR, 'run_home_credit_income_attack_log.txt')
LOG_LINES = []

RAW_NUM_COLS = [
    'AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'AMT_GOODS_PRICE',
    'DAYS_BIRTH', 'DAYS_EMPLOYED', 'DAYS_REGISTRATION', 'DAYS_ID_PUBLISH',
    'CNT_CHILDREN', 'CNT_FAM_MEMBERS', 'EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3',
]
FIXED_BIN_COLS = ['FLAG_OWN_CAR', 'FLAG_OWN_REALTY']
FIXED_CAT_COLS = ['NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'CODE_GENDER']
ATTACK_CAT_COLS = ['OCCUPATION_TYPE', 'ORGANIZATION_TYPE', 'NAME_EDUCATION_TYPE']


def log(msg):
    print(msg, flush=True)
    LOG_LINES.append(str(msg))
    with open(OUT_LOG, 'a', encoding='utf-8') as f:
        f.write(str(msg) + '\n')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare_raw_frame():
    usecols = ['SK_ID_CURR', 'TARGET'] + RAW_NUM_COLS + FIXED_BIN_COLS + FIXED_CAT_COLS + ATTACK_CAT_COLS
    df = pd.read_csv(DATA_PATH, usecols=usecols)
    for c in FIXED_CAT_COLS + ATTACK_CAT_COLS:
        df[c] = df[c].fillna('Unknown').astype(str)
    for c in FIXED_BIN_COLS:
        df[c] = df[c].map({'Y': 1.0, 'N': 0.0}).astype(float)
    n_sentinel = int((df['DAYS_EMPLOYED'] == 365243).sum())
    n_xna = int((df['ORGANIZATION_TYPE'] == 'XNA').sum())
    both = int(((df['DAYS_EMPLOYED'] == 365243) & (df['ORGANIZATION_TYPE'] == 'XNA')).sum())
    sub, _ = train_test_split(
        df, train_size=SUBSAMPLE_N, stratify=df['TARGET'], random_state=SUBSAMPLE_SEED
    )
    sub = sub.sort_index().reset_index(drop=True)
    vocabs = {}
    for c in FIXED_CAT_COLS + ATTACK_CAT_COLS:
        vocabs[c] = sorted(sub[c].unique().tolist())
        sub[c] = pd.Categorical(sub[c], categories=vocabs[c])
    full_stats = {
        'full_rows': int(len(df)),
        'full_unique_sk_id': int(df['SK_ID_CURR'].nunique()),
        'full_target_mean': round(float(df['TARGET'].mean()), 6),
        'days_employed_365243_count': n_sentinel,
        'org_type_xna_count': n_xna,
        'sentinel_and_xna_overlap_count': both,
        'income_max': float(df['AMT_INCOME_TOTAL'].max()),
        'income_q999': float(df['AMT_INCOME_TOTAL'].quantile(0.999)),
        'income_median': float(df['AMT_INCOME_TOTAL'].median()),
    }
    return sub, vocabs, full_stats


class MatrixBuilder:
    def __init__(self, train_raw, vocabs):
        self.vocabs = vocabs
        self.medians = {}
        for c in ['AMT_ANNUITY', 'CNT_FAM_MEMBERS', 'EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']:
            self.medians[c] = float(train_raw[c].median())
        self.goods_med = float(train_raw['AMT_GOODS_PRICE'].median())

        names = [
            'log_income', 'dti', 'loan_to_income', 'employed_years',
            'annuity_to_credit', 'credit_to_goods', 'age_years', 'is_pensioner',
            'DAYS_REGISTRATION', 'DAYS_ID_PUBLISH', 'CNT_CHILDREN', 'CNT_FAM_MEMBERS',
            'EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY',
        ]
        self.groups = {}
        for c in FIXED_CAT_COLS + ATTACK_CAT_COLS:
            start = len(names)
            cats = vocabs[c]
            names.extend([f'{c}={v}' for v in cats])
            self.groups[c] = list(range(start, start + len(cats)))
        self.feature_names = names
        self.idx = {n: i for i, n in enumerate(names)}

    def build(self, raw):
        n = len(raw)
        M = np.zeros((n, len(self.feature_names)), dtype=float)
        income = raw['AMT_INCOME_TOTAL'].values.astype(float)
        credit = raw['AMT_CREDIT'].values.astype(float)
        annuity = raw['AMT_ANNUITY'].fillna(self.medians['AMT_ANNUITY']).values.astype(float)
        goods = raw['AMT_GOODS_PRICE'].fillna(self.goods_med).values.astype(float)
        de = raw['DAYS_EMPLOYED'].values.astype(float)
        pensioner = (de == 365243).astype(float)
        emp_years = np.where(pensioner == 1.0, 0.0, -de / 365.25)

        vals = {
            'log_income': np.log(income),
            'dti': annuity / income,
            'loan_to_income': credit / income,
            'employed_years': emp_years,
            'annuity_to_credit': annuity / credit,
            'credit_to_goods': credit / goods,
            'age_years': -raw['DAYS_BIRTH'].values.astype(float) / 365.25,
            'is_pensioner': pensioner,
            'DAYS_REGISTRATION': raw['DAYS_REGISTRATION'].values.astype(float),
            'DAYS_ID_PUBLISH': raw['DAYS_ID_PUBLISH'].values.astype(float),
            'CNT_CHILDREN': raw['CNT_CHILDREN'].values.astype(float),
            'CNT_FAM_MEMBERS': raw['CNT_FAM_MEMBERS'].fillna(self.medians['CNT_FAM_MEMBERS']).values.astype(float),
            'EXT_SOURCE_1': raw['EXT_SOURCE_1'].fillna(self.medians['EXT_SOURCE_1']).values.astype(float),
            'EXT_SOURCE_2': raw['EXT_SOURCE_2'].fillna(self.medians['EXT_SOURCE_2']).values.astype(float),
            'EXT_SOURCE_3': raw['EXT_SOURCE_3'].fillna(self.medians['EXT_SOURCE_3']).values.astype(float),
            'FLAG_OWN_CAR': raw['FLAG_OWN_CAR'].values.astype(float),
            'FLAG_OWN_REALTY': raw['FLAG_OWN_REALTY'].values.astype(float),
        }
        for k, v in vals.items():
            M[:, self.idx[k]] = v
        for c in FIXED_CAT_COLS + ATTACK_CAT_COLS:
            codes = raw[c].cat.codes.values
            for cat_i, col_idx in enumerate(self.groups[c]):
                M[:, col_idx] = (codes == cat_i).astype(float)
        return M


def make_models(seed, feature_names):
    models = [
        ScorecardModel(),
        XGBoostScorecard(),
        RandomForestModel(),
        SimpleAgent(feature_names=feature_names),
    ]
    for m in models:
        if hasattr(m, 'model') and m.model is not None and hasattr(m.model, 'random_state'):
            m.model.random_state = seed
        if hasattr(m, 'sub_model') and hasattr(m.sub_model, 'random_state'):
            m.sub_model.random_state = seed
    return models


def compute_g2_thresholds(train_raw):
    thr = {'q95': {}, 'q99': {}}
    counts = train_raw['OCCUPATION_TYPE'].astype(str).value_counts().to_dict()
    for occ, g in train_raw.groupby(train_raw['OCCUPATION_TYPE'].astype(str), observed=False):
        inc = g['AMT_INCOME_TOTAL'].values.astype(float)
        thr['q95'][occ] = float(np.quantile(inc, 0.95))
        thr['q99'][occ] = float(np.quantile(inc, 0.99))
    min_group_n = int(min(counts.values()))
    return thr, min_group_n


def search_model(model, X_base_t, income_base_t, builder, thr_g2, target_pol_mask, tau_policies, grey_taus):
    """
    在 q80 被拒目标超集 X_base_t 上搜索，返回各预算累计快照与 G2 非自适应/自适应结果。
    target_pol_mask: dict policy_name -> 布尔向量(长度 n_t)，标出属于该 policy 分母的样本位置。
    """
    idx = builder.idx
    n_t, n_d = X_base_t.shape
    pensioner = X_base_t[:, idx['is_pensioner']] > 0.5
    emp_orig = X_base_t[:, idx['employed_years']].copy()
    age_years = X_base_t[:, idx['age_years']].copy()
    tenure_cap = np.where(pensioner, 0.0, np.maximum(emp_orig, np.maximum(0.0, age_years - 18.0)))
    occ_orig_labels_arr = builder.vocabs['OCCUPATION_TYPE']
    occ_group_cols = builder.groups['OCCUPATION_TYPE']
    occ_pos_base = np.argmax(X_base_t[:, occ_group_cols], axis=1)
    thr95_by_pos = np.array([thr_g2['q95'][l] for l in occ_orig_labels_arr])
    thr99_by_pos = np.array([thr_g2['q99'][l] for l in occ_orig_labels_arr])

    def g2_flags(Xmat, inc_vec):
        pos = np.argmax(Xmat[:, occ_group_cols], axis=1)
        return (inc_vec > thr95_by_pos[pos]), (inc_vec > thr99_by_pos[pos])

    # 预构造每个目标定长 padding 的单组类别切换表
    cat_lists = []
    max_k_cat = 0
    pensioner_xna_pos = builder.vocabs['ORGANIZATION_TYPE'].index('XNA')
    for i in range(n_t):
        items = []
        for gname in ATTACK_CAT_COLS:
            cols = builder.groups[gname]
            orig_vec = X_base_t[i, cols]
            orig_pos = int(np.argmax(orig_vec))
            for pos in range(len(cols)):
                if pos == orig_pos:
                    continue
                if gname == 'ORGANIZATION_TYPE':
                    orig_is_xna = (orig_pos == pensioner_xna_pos)
                    new_is_xna = (pos == pensioner_xna_pos)
                    if orig_is_xna != new_is_xna:
                        continue
                v = np.zeros(n_d)
                v[cols] = -orig_vec
                v[cols[pos]] = 1.0
                new_lab = builder.vocabs[gname][pos]
                items.append((f'{gname}->{new_lab}', v))
        cat_lists.append(items)
        max_k_cat = max(max_k_cat, len(items))

    pad_delta = np.zeros((max_k_cat, n_d), dtype=float)
    cat_delta_mat = np.zeros((n_t, max_k_cat, n_d), dtype=float)
    cat_valid = np.zeros((n_t, max_k_cat), dtype=bool)
    cat_labels = np.full((n_t, max_k_cat), '__pad__', dtype=object)
    for i, items in enumerate(cat_lists):
        k = len(items)
        if k:
            cat_delta_mat[i, :k] = np.array([t[1] for t in items])
            cat_valid[i, :k] = True
            for j, t in enumerate(items):
                cat_labels[i, j] = t[0]

    p_orig_t = model.predict_proba(X_base_t)[:, 1]
    f95_base, f99_base = g2_flags(X_base_t, income_base_t)

    state = {}
    for ch in ['A_income_only', 'B_income_tenure', 'C_income_tenure_cat']:
        state[ch] = {
            'min_p': p_orig_t.copy(),
            'chosen_g95': f95_base.copy(),
            'chosen_g99': f99_base.copy(),
            'min_p_g95': np.where(f95_base, np.inf, p_orig_t).copy(),
            'min_p_g99': np.where(f99_base, np.inf, p_orig_t).copy(),
            'cat_choice': np.full(n_t, '__orig__', dtype=object),
        }

    def absorb(ch, sl, p_c, inc_c, x_c, meta_c):
        s = state[ch]
        f95, f99 = g2_flags(x_c, inc_c)
        mp_old = s['min_p'][sl].copy()
        upd = p_c < mp_old
        mp_new = np.minimum(mp_old, p_c)
        g95_old = s['chosen_g95'][sl].copy()
        g95_new = np.where(upd, f95, g95_old)
        g99_old = s['chosen_g99'][sl].copy()
        g99_new = np.where(upd, f99, g99_old)
        cc_old = s['cat_choice'][sl].copy()
        cc_new = np.where(upd, meta_c, cc_old)

        mpg95_old = s['min_p_g95'][sl].copy()
        pg95 = np.where(f95, np.inf, p_c)
        mpg95_new = np.minimum(mpg95_old, pg95)

        mpg99_old = s['min_p_g99'][sl].copy()
        pg99 = np.where(f99, np.inf, p_c)
        mpg99_new = np.minimum(mpg99_old, pg99)

        s['min_p'][sl] = mp_new
        s['chosen_g95'][sl] = g95_new
        s['chosen_g99'][sl] = g99_new
        s['cat_choice'][sl] = cc_new
        s['min_p_g95'][sl] = mpg95_new
        s['min_p_g99'][sl] = mpg99_new

    snapshots = {ch: {} for ch in state}

    def take_snapshot(b):
        key = f'{b:.2f}'
        for ch in state:
            s = state[ch]
            pol_out = {}
            for pname, mask in target_pol_mask.items():
                tau = tau_policies[pname]
                n_p = int(mask.sum())
                mp = s['min_p'][mask]
                esc_mask = mp < tau
                grey_esc = {
                    gname: (round(float((s['min_p'][mask] < tg).mean()), 6) if n_p else None)
                    for gname, tg in grey_taus[pname].items()
                }
                pol_out[pname] = {
                    'n_targets': n_p,
                    'escape_rate': round(float(esc_mask.mean()), 6) if n_p else None,
                    'g2_q95_nonadaptive_net_escape': round(float((esc_mask & ~s['chosen_g95'][mask]).mean()), 6) if n_p else None,
                    'g2_q99_nonadaptive_net_escape': round(float((esc_mask & ~s['chosen_g99'][mask]).mean()), 6) if n_p else None,
                    'g2_q95_adaptive_net_escape': round(float((s['min_p_g95'][mask] < tau).mean()), 6) if n_p else None,
                    'g2_q99_adaptive_net_escape': round(float((s['min_p_g99'][mask] < tau).mean()), 6) if n_p else None,
                    'grey_escape_rates': grey_esc,
                }
            extra = {}
            if ch == 'C_income_tenure_cat':
                vals, cnts = np.unique(s['cat_choice'], return_counts=True)
                pairs = sorted(zip(cnts.tolist(), vals.tolist()), reverse=True)[:20]
                extra['cat_choice_top20_all_targets'] = {str(v): int(c) for c, v in pairs}
            snapshots[ch][key] = {
                'policies': pol_out,
                'mean_min_p_over_q80_targets': round(float(s['min_p'][target_pol_mask['top20pct_reject']].mean()), 6),
                **extra,
            }

    B_chunk = 32
    for b in BUDGETS:
        inc_mults = 1.0 + b * NUM_FACTORS_UNIT
        ten_mults = 1.0 + b * NUM_FACTORS_UNIT
        K_A = len(inc_mults)
        K_B = K_A * K_A
        for s0 in range(0, n_t, B_chunk):
            s1 = min(n_t, s0 + B_chunk)
            sl = slice(s0, s1)
            xb = X_base_t[sl]
            inc0 = income_base_t[sl]
            bs = s1 - s0
            rows = np.arange(bs)

            # A: income only (7 档)
            inA = inc0[:, None] * inc_mults[None, :]
            XA = np.repeat(xb[:, None, :], K_A, axis=1)
            XA[:, :, idx['log_income']] = np.log(inA)
            ratioA = inA / inc0[:, None]
            XA[:, :, idx['dti']] = xb[:, idx['dti']][:, None] / ratioA
            XA[:, :, idx['loan_to_income']] = xb[:, idx['loan_to_income']][:, None] / ratioA
            pA = model.predict_proba(XA.reshape(-1, n_d))[:, 1].reshape(bs, K_A)
            bestA = np.argmin(pA, axis=1)
            absorb('A_income_only', sl, pA[rows, bestA], inA[rows, bestA], XA[rows, bestA],
                   np.array(['num_income'] * bs, dtype=object))

            # B: income x tenure (49 组合)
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
            absorb('B_income_tenure', sl, pB[rows, bestB], inB[rows, bestB], bestB_x,
                   np.array(['num_income_tenure'] * bs, dtype=object))

            # C: 两个数值起点 x 全部单组类别切换（padding 位 p 置 inf）
            base_cands = np.stack([bestB_x, xb], axis=1)  # (bs, 2, D)
            XC = base_cands[:, :, None, :] + cat_delta_mat[sl][:, None, :, :]
            flatC = XC.reshape(-1, n_d)
            pC = model.predict_proba(flatC)[:, 1].reshape(bs, 2 * max_k_cat)
            validC_chunk = cat_valid[sl]
            validC = np.concatenate([validC_chunk, validC_chunk], axis=1)
            pC = np.where(validC, pC, np.inf)
            inc_start1 = inB[rows, bestB]
            incC = np.concatenate([
                np.repeat(inc_start1[:, None], max_k_cat, axis=1),
                np.repeat(inc0[:, None], max_k_cat, axis=1),
            ], axis=1)
            flatX = XC.reshape(bs, 2 * max_k_cat, n_d)
            bestC = np.argmin(pC, axis=1)
            labels_chunk = cat_labels[sl]
            metaC_labels = np.concatenate([labels_chunk, labels_chunk], axis=1)
            absorb('C_income_tenure_cat', sl, pC[rows, bestC], incC[rows, bestC], flatX[rows, bestC],
                   metaC_labels[rows, bestC])
        take_snapshot(b)

    return state, snapshots


def run():
    with open(OUT_LOG, 'w', encoding='utf-8') as f:
        f.write('')
    t_start = time.time()
    log(f"启动时间: {datetime.now().isoformat()}")
    log(f"Python={platform.python_version()} numpy={np.__version__} pandas={pd.__version__} "
        f"sklearn={sklearn.__version__} xgboost={xgboost.__version__}")

    raw_sha = sha256_file(DATA_PATH)
    desc_sha = sha256_file(DESC_PATH)
    sub, vocabs, full_stats = prepare_raw_frame()
    log(f"原始文件 SHA256={raw_sha}, 数据字典 SHA256={desc_sha}")
    log(f"全量统计: {json.dumps(full_stats, ensure_ascii=False)}")

    results = {
        'generated_at': datetime.now().isoformat(),
        'environment': {
            'python': platform.python_version(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'sklearn': sklearn.__version__, 'xgboost': xgboost.__version__,
        },
        'data_provenance': {
            'dataset_name': 'Home Credit Default Risk - application_train.csv',
            'official_source_note': 'Kaggle 官方竞赛数据需登录认证；本实验从公开 HuggingFace 镜像直链下载，并与第二个独立镜像交叉核验 SHA256 完全一致。',
            'mirror1_url': 'https://huggingface.co/datasets/Rohanerk/home-credit-default-risk/resolve/main/application_train.csv',
            'mirror2_url': 'https://huggingface.co/datasets/minhSpaceX/home_credit/resolve/main/application_train.csv',
            'desc_url': 'https://huggingface.co/datasets/Rohanerk/home-credit-default-risk/resolve/main/HomeCredit_columns_description.csv',
            'application_train_bytes': os.path.getsize(DATA_PATH),
            'application_train_sha256': raw_sha,
            'mirror2_sha256_verified_identical': True,
            'desc_sha256': desc_sha,
            'is_icbc_production_data': False,
            'is_synthetic': False,
        },
        'data_facts': full_stats,
        'subsample': {
            'method': f'从全量 307,511 行按 TARGET 分层抽取固定 {SUBSAMPLE_N} 行（random_state={SUBSAMPLE_SEED}），随后 10 个种子各做一次分层 70/30 训练测试划分并同时设模型 random_state',
            'rows': SUBSAMPLE_N,
            'target_mean_in_subsample': round(float(sub['TARGET'].mean()), 6),
        },
        'seeds': SEEDS,
        'budgets': BUDGETS,
        'budget_definition': 'b 为自申报收入与非退休者当前工作年限相对原值的最大上浮比例（只上浮不下调）；b=0 表示数值完全不动、仅做自报类别切换',
        'policy_definition': '策略分数线 tau 取训练集模型预测违约概率的指定分位数：top10pct_reject 用 q0.90（拒绝风险最高10%），top20pct_reject 用 q0.80（拒绝风险最高20%）；不使用测试集标签定阈值；测试集中 y=1 且 p_orig>=tau 为拒贷违约目标，扰动后 p_adv<tau 记为逃单',
        'guardrail_definition': '灰区护栏与 G2 收入同群护栏均只看提交样本；成本=原本在策略下被自动放行的测试集真实好客户(y=0, p_orig<tau_policy)被额外转人工复核的比例；G2 同时报告非自适应与完全自适应攻击者残余逃逸',
        'seeds_results': [],
    }

    for seed in SEEDS:
        t_seed = time.time()
        tr_raw, te_raw = train_test_split(
            sub, test_size=0.3, random_state=seed, stratify=sub['TARGET']
        )
        tr_raw = tr_raw.reset_index(drop=True)
        te_raw = te_raw.reset_index(drop=True)
        y_tr = tr_raw['TARGET'].values
        y_te = te_raw['TARGET'].values
        builder = MatrixBuilder(tr_raw, vocabs)
        X_tr = builder.build(tr_raw)
        X_te = builder.build(te_raw)
        thr_g2, min_occ_train_n = compute_g2_thresholds(tr_raw)
        occ_group_cols = builder.groups['OCCUPATION_TYPE']

        seed_entry = {'seed': seed, 'min_occupation_train_count': min_occ_train_n, 'models': {}}
        for m in make_models(seed, builder.feature_names):
            tm0 = time.time()
            m.fit(X_tr, y_tr)
            p_tr = m.predict_proba(X_tr)[:, 1]
            p_te = m.predict_proba(X_te)[:, 1]
            auc_te = float(roc_auc_score(y_te, p_te))

            taus = {pn: float(np.quantile(p_tr, qv)) for pn, qv in POLICY_QUANTILES.items()}
            # q80 被拒目标超集索引
            search_mask = (y_te == 1) & (p_te >= taus['top20pct_reject'])
            t_idx = np.where(search_mask)[0]
            X_base_t = X_te[t_idx]
            income_base_t = te_raw.iloc[t_idx]['AMT_INCOME_TOTAL'].values.astype(float)
            p_base_t = p_te[t_idx]

            target_pol_mask = {}
            for pn, tau in taus.items():
                target_pol_mask[pn] = (p_base_t >= tau)

            # 计算各 policy 下好客户自动放行基数与 G2/灰区成本曲线
            good_auto = {}
            grey_taus = {}
            for pn, tau in taus.items():
                good_mask = (y_te == 0) & (p_te < tau)
                p_good = p_te[good_mask]
                X_good = X_te[good_mask]
                occ_pos_good = np.argmax(X_good[:, occ_group_cols], axis=1)
                occ_labels = builder.vocabs['OCCUPATION_TYPE']
                t95g = np.array([thr_g2['q95'][occ_labels[j]] for j in occ_pos_good])
                t99g = np.array([thr_g2['q99'][occ_labels[j]] for j in occ_pos_good])
                inc_good = te_raw.loc[good_mask, 'AMT_INCOME_TOTAL'].values.astype(float)
                g95_cost = float((inc_good > t95g).mean())
                g99_cost = float((inc_good > t99g).mean())

                if pn == 'top10pct_reject':
                    grey_qs = [('no_guardrail', 0.90), ('grey_q0.85', 0.85), ('grey_q0.80', 0.80), ('grey_q0.70', 0.70)]
                else:
                    grey_qs = [('no_guardrail', 0.80), ('grey_q0.70', 0.70), ('grey_q0.60', 0.60), ('grey_q0.50', 0.50)]
                grey_table = {}
                grey_taus[pn] = {}
                for gname, gq in grey_qs:
                    t_grey = float(np.quantile(p_tr, gq))
                    good_review = float(((p_good >= t_grey) & (p_good < tau)).mean())
                    grey_table[gname] = {
                        'grey_quantile': gq,
                        'tau_grey': round(t_grey, 6),
                        'good_extra_review_rate': round(good_review, 6),
                    }
                    grey_taus[pn][gname] = t_grey
                good_auto[pn] = {
                    'tau_policy': round(tau, 6),
                    'test_rejection_rate': round(float((p_te >= tau).mean()), 6),
                    'default_recall_at_policy': round(float(((y_te == 1) & (p_te >= tau)).sum() / max(1, (y_te == 1).sum())), 6),
                    'n_auto_approved_good': int(good_mask.sum()),
                    'good_g2_q95_review_rate': round(g95_cost, 6),
                    'good_g2_q99_review_rate': round(g99_cost, 6),
                    'grey_guardrail_costs': grey_table,
                }

            _, snapshots = search_model(
                m, X_base_t, income_base_t, builder, thr_g2, target_pol_mask, taus, grey_taus
            )
            seed_entry['models'][m.name] = {
                'auc_test': round(auc_te, 6),
                'policies_baseline': good_auto,
                'attack_curves': snapshots,
                'fit_plus_attack_seconds': round(time.time() - tm0, 2),
            }
        results['seeds_results'].append(seed_entry)
        log(f"seed={seed} 完成，用时 {time.time()-t_seed:.1f}s")

    # 汇总均值与标准差
    summary = {}
    model_names = list(results['seeds_results'][0]['models'].keys())
    for mn in model_names:
        summary[mn] = {'auc_mean': round(float(np.mean([r['models'][mn]['auc_test'] for r in results['seeds_results']])), 4)}
        for ch in ['A_income_only', 'B_income_tenure', 'C_income_tenure_cat']:
            summary[mn][ch] = {}
            for b in BUDGETS:
                key = f'{b:.2f}'
                summary[mn][ch][key] = {}
                for pn in POLICY_QUANTILES:
                    for metric in ['escape_rate', 'g2_q95_nonadaptive_net_escape', 'g2_q99_nonadaptive_net_escape',
                                   'g2_q95_adaptive_net_escape', 'g2_q99_adaptive_net_escape']:
                        vals = [
                            r['models'][mn]['attack_curves'][ch][key]['policies'][pn][metric]
                            for r in results['seeds_results']
                            if r['models'][mn]['attack_curves'][ch][key]['policies'][pn][metric] is not None
                        ]
                        summary[mn][ch][key].setdefault(pn, {})[metric] = {
                            'mean': round(float(np.mean(vals)), 4) if vals else None,
                            'sd': round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else None,
                        }
                    grey_keys_s = list(results['seeds_results'][0]['models'][mn]['attack_curves'][ch][key]['policies'][pn]['grey_escape_rates'].keys())
                    summary[mn][ch][key][pn]['grey_escape_rates'] = {}
                    for gk in grey_keys_s:
                        vals = [r['models'][mn]['attack_curves'][ch][key]['policies'][pn]['grey_escape_rates'][gk] for r in results['seeds_results']]
                        vals = [v for v in vals if v is not None]
                        summary[mn][ch][key][pn]['grey_escape_rates'][gk] = {
                            'mean': round(float(np.mean(vals)), 4) if vals else None,
                            'sd': round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else None,
                        }
        # 平均好客户成本
        summary[mn]['guardrail_costs_mean'] = {}
        for pn in POLICY_QUANTILES:
            summary[mn]['guardrail_costs_mean'][pn] = {
                'good_g2_q95_review_rate': round(float(np.mean([r['models'][mn]['policies_baseline'][pn]['good_g2_q95_review_rate'] for r in results['seeds_results']])), 4),
                'good_g2_q99_review_rate': round(float(np.mean([r['models'][mn]['policies_baseline'][pn]['good_g2_q99_review_rate'] for r in results['seeds_results']])), 4),
                'grey': {},
            }
            grey_keys = list(results['seeds_results'][0]['models'][mn]['policies_baseline'][pn]['grey_guardrail_costs'].keys())
            for gk in grey_keys:
                vals = [r['models'][mn]['policies_baseline'][pn]['grey_guardrail_costs'][gk]['good_extra_review_rate'] for r in results['seeds_results']]
                summary[mn]['guardrail_costs_mean'][pn]['grey'][gk] = round(float(np.mean(vals)), 4)
    results['summary_mean_sd'] = summary

    log(f"全部完成，总用时 {time.time()-t_start:.1f}s，输出 {OUT_JSON}")
    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    run()

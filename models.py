"""
自包含模型包装器（从 icbc-smart-audit models/train_models.py 原样抽取类定义，训练与预测逻辑零改动）。
统一接口：fit(X, y), predict(X), predict_proba(X)。
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

np.random.seed(42)


class BaseModel:
    """统一模型接口基类"""

    def __init__(self, name, model_type):
        self.name = name
        self.model_type = model_type  # "scorecard" | "ml" | "agent"
        self.fitted = False
        self.scaler = None

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError

    def decision_function(self, X):
        """返回决策分数（可正可负，用于校准性分析）"""
        proba = self.predict_proba(X)
        return proba[:, 1] - 0.5  # 中心化

    def feature_importances(self):
        """返回特征重要性（如果模型支持）"""
        return None

    def summary(self):
        """模型摘要"""
        return f"[{self.model_type}] {self.name}"


class ScorecardModel(BaseModel):
    """
    工行传统评分卡——本质是LogisticRegression
    特点：可解释（系数即权重），但表达能力有限
    """

    def __init__(self):
        super().__init__(name="ICBC_Scorecard_LR", model_type="scorecard")
        self.model = LogisticRegression(max_iter=2000, C=1.0, solver='lbfgs')

    def fit(self, X, y):
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.fitted = True
        return self

    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def predict_proba(self, X):
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def feature_importances(self):
        if self.fitted:
            return np.abs(self.model.coef_[0])
        return None


class XGBoostScorecard(BaseModel):
    """
    工行现代评分卡——XGBoost/LightGBM
    特点：精度高，但黑箱性强（树的组合难解释）
    """

    def __init__(self):
        super().__init__(name="ICBC_XGBoost_Risk", model_type="scorecard")
        if XGBOOST_AVAILABLE:
            self.model = xgb.XGBClassifier(
                n_estimators=200, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbosity=0
            )
        else:
            self.model = RandomForestClassifier(
                n_estimators=200, max_depth=5, random_state=42
            )

    def fit(self, X, y):
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.fitted = True
        return self

    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def predict_proba(self, X):
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def feature_importances(self):
        if self.fitted:
            return self.model.feature_importances_
        return None


class RandomForestModel(BaseModel):
    """
    通用传统ML模型
    特点：中等黑箱性，可做对比baseline
    """

    def __init__(self):
        super().__init__(name="ICBC_RandomForest", model_type="ml")
        self.model = RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42
        )

    def fit(self, X, y):
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.fitted = True
        return self

    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def predict_proba(self, X):
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)

    def feature_importances(self):
        if self.fitted:
            return self.model.feature_importances_
        return None


class SimpleAgent(BaseModel):
    """
    模拟工行的Agent/规则引擎混合系统
    特点：有显式规则 + 黑箱ML，最接近真实Agent架构

    架构（2026-11-24 评审整改：人机协同分流）：
      ML 子模型打分 → 硬规则仅做"检测报警"（不再自动改变分数）
      → 命中规则的样本标记为"待人工复核"，由人工确认后处置
    依据：金发〔2026〕8 号文"人工监督、干预和退出机制"条款。
    旧版"违反硬规则 → 概率强制提到 0.9 直接拒贷"属于自设硬规则
    自动处置，已被评审认定为 artifact，本版移除。
    """

    def __init__(self, feature_names=None):
        super().__init__(name="ICBC_Hybrid_Agent", model_type="agent")
        self.sub_model = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=42)
        self.feature_names = feature_names or []
        self.rule_thresholds = {}  # 硬规则阈值

    def fit(self, X, y):
        # 硬规则：从训练数据自适应计算，只标记最极端的 1% 样本
        # 三个简单直觉规则（不限定具体列名，自动匹配）
        feature_cols = X.columns.tolist() if hasattr(X, 'columns') else []
        X_np = X.values if hasattr(X, 'values') else np.array(X)

        self.hard_rules = []

        # 规则1：找年龄相关特征 → <18 视为极端
        # 精确匹配：整词 age，避免 'marriage' 被 'age' 子串误匹配
        import re as _re
        age_col = None
        for c in feature_cols:
            cl = c.lower()
            if cl == 'age' or cl.endswith('_age') or _re.search(r'\bage\b', cl):
                age_col = c
                break
        if age_col:
            age_idx = feature_cols.index(age_col)
            self.hard_rules.append((age_col, 18, 'lt', '年龄<18'))

        # 规则2：找金额/额度相关特征 → 99%分位以上视为极端
        # 精确匹配整词：amount, loan, credit, debt, limit_bal
        amount_col = None
        amount_kw = ['amount', 'loan', 'credit', 'debt', 'limit_bal']
        for c in feature_cols:
            cl = c.lower()
            if any(_re.search(rf'\b{k}\b', cl) for k in amount_kw):
                amount_col = c
                break
        if amount_col:
            amount_idx = feature_cols.index(amount_col)
            amount_threshold = np.percentile(X_np[:, amount_idx], 99)
            self.hard_rules.append((amount_col, amount_threshold, 'gt', f'金额>99%分位({amount_threshold:.0f})'))

        # 规则3：找期限/周期相关特征 → 99%分位以上
        duration_col = None
        dur_kw = ['duration', 'term', 'period', 'tenure']
        for c in feature_cols:
            cl = c.lower()
            if any(_re.search(rf'\b{k}\b', cl) for k in dur_kw):
                duration_col = c
                break
        if duration_col:
            dur_idx = feature_cols.index(duration_col)
            dur_threshold = np.percentile(X_np[:, dur_idx], 99)
            self.hard_rules.append((duration_col, dur_threshold, 'gt', f'期限>99%分位({dur_threshold:.1f})'))

        # 子模型用 class_weight='balanced' 处理不平衡
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        self.sub_model.fit(X_scaled, y)
        self.fitted = True
        return self

    def _check_hard_rules(self, X):
        """检查硬规则——任何一条触发都要警告"""
        violations = np.zeros(len(X), dtype=bool)
        X_cols = X.columns.tolist() if hasattr(X, 'columns') else None

        for col_name, threshold, direction, desc in self.hard_rules:
            if X_cols and col_name in X_cols:
                col_idx = X_cols.index(col_name)
                col_data = X.iloc[:, col_idx].values if hasattr(X, 'iloc') else X[:, col_idx]
            elif hasattr(X, 'shape') and col_name in self.feature_names:
                col_idx = self.feature_names.index(col_name)
                col_data = X[:, col_idx]
            else:
                # 这个特征不在当前数据中，跳过
                continue

            if direction == 'lt':
                violations |= (col_data < threshold)
            elif direction == 'gt':
                violations |= (col_data > threshold)

        return violations

    def predict(self, X):
        proba = self.predict_proba(X)
        return (proba[:, 1] > 0.5).astype(int)

    def predict_proba(self, X):
        X_scaled = self.scaler.transform(X)
        ml_proba = self.sub_model.predict_proba(X_scaled)

        # 2026-11-24 评审整改：硬规则从"自动处置"改为"检测报警"。
        # 规则命中只产生人工复核标记，不再强制改写概率——
        # 旧版 `np.maximum(ml_proba[violations,1], 0.9)` 是自设硬规则
        # artifact（漂移实验中"Agent 最敏感"的根源），已删除。
        self._last_review_flags = self._check_hard_rules(X)
        return ml_proba

    def human_review_flags(self, X):
        """人机协同分流：返回需要人工复核的样本掩码（True=待复核）"""
        return self._check_hard_rules(X)

    def review_ratio(self, X):
        """人工复核分流率：命中硬规则报警的样本占比"""
        flags = self.human_review_flags(X)
        return float(flags.mean()) if len(flags) else 0.0

    def feature_importances(self):
        if self.fitted:
            return self.sub_model.feature_importances_
        return None


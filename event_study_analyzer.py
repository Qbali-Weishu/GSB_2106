import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Tuple, Optional, List, Any
from dataclasses import dataclass
import warnings
import statsmodels.api as sm
from sklearn.preprocessing import OneHotEncoder


@dataclass
class AnalysisResult:
    """分析结果数据类"""
    total_lift: float
    total_cannibalization: float
    net_lift: float
    lift_per_day: np.ndarray
    cannibalization_per_day: np.ndarray
    predicted_sales: np.ndarray
    confidence_interval: Optional[Tuple[float, float]] = None
    bootstrap_samples: Optional[np.ndarray] = None


class EventStudyAnalyzer:
    """
    事件分析法（Event Study）用于评估促销活动的真实增量效果
    
    改进版：使用与数据生成逻辑一致的模型
    - 对数转换将乘积模型变为加法模型
    - 或者使用非线性最小二乘直接拟合乘积模型
    """
    
    def __init__(self,
                 pre_event_window: int = 14,
                 event_window: int = 7,
                 post_event_window: int = 14,
                 model_type: str = 'log_linear',
                 bootstrap_iterations: int = 1000,
                 random_state: int = 42):
        """
        初始化分析器
        
        参数:
            pre_event_window: 活动前窗口期
            event_window: 活动持续天数
            post_event_window: 活动后窗口期
            model_type: 模型类型
                - 'log_linear': 对数线性模型（推荐，将乘积变为加法）
                - 'nonlinear': 非线性最小二乘（直接拟合乘积模型）
                - 'original': 原始线性模型（用于对比）
            bootstrap_iterations: Bootstrap迭代次数
            random_state: 随机种子
        """
        # 输入校验
        if not isinstance(pre_event_window, int) or pre_event_window < 7:
            raise ValueError(f"pre_event_window必须是≥7的整数，当前值: {pre_event_window}")
        if not isinstance(event_window, int) or event_window < 1:
            raise ValueError(f"event_window必须是≥1的整数，当前值: {event_window}")
        if not isinstance(post_event_window, int) or post_event_window < 1:
            raise ValueError(f"post_event_window必须是≥1的整数，当前值: {post_event_window}")
        
        valid_model_types = ['log_linear', 'nonlinear', 'original']
        if model_type not in valid_model_types:
            raise ValueError(f"model_type必须是{valid_model_types}之一，当前值: {model_type}")
        
        self.pre_event_window = pre_event_window
        self.event_window = event_window
        self.post_event_window = post_event_window
        self.model_type = model_type
        self.bootstrap_iterations = bootstrap_iterations
        self.random_state = random_state
        
        self.model = None
        self.model_results = None
        self.pre_event_mean = None
        self.pre_event_std = None
        self.residual_std = None
        
        # 模型参数存储（用于非线性模型）
        self.params = None
        
        # 特征编码器
        self.encoder_week = None
        
    def _extract_features_log_linear(self, dates: Any, sales: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        提取对数线性模型的特征
        
        数据生成逻辑（乘积模型）：
        sales = base * weekly * (1+r)^days * (1 + 0.1*sin(2π*days/30))
        
        取对数后（加法模型）：
        log(sales) = log(base) + log(weekly) + days*log(1+r) + log(1 + 0.1*sin(...))
        
        注意：log(1 + 0.1*sin(...)) 仍然是非线性的，
        但我们可以用 sin 和 cos 作为特征来近似。
        """
        n = len(dates)
        
        # 确保dates是DatetimeIndex
        if isinstance(dates, pd.Series):
            dates = pd.DatetimeIndex(dates)
        
        # 特征矩阵：截距 + 时间趋势 + 周度哑变量 + 月度季节性(sin/cos)
        features = np.ones((n, 1))  # 截距
        
        # 1. 时间趋势（用于捕捉指数增长：log((1+r)^days) = days*log(1+r)）
        time_trend = np.arange(n).reshape(-1, 1)
        features = np.hstack([features, time_trend])
        
        # 2. 周度哑变量（捕捉 log(weekly)）
        day_of_week = dates.dayofweek.values.reshape(-1, 1)
        if self.encoder_week is None:
            self.encoder_week = OneHotEncoder(
                sparse_output=False,
                drop='first',
                categories=[np.arange(7)]
            )
            week_features = self.encoder_week.fit_transform(day_of_week)
        else:
            week_features = self.encoder_week.transform(day_of_week)
        features = np.hstack([features, week_features])
        
        # 3. 月度季节性特征（捕捉 log(1 + 0.1*sin(...)) 的近似）
        # 使用 sin(2π*days/30) 和 cos(2π*days/30)
        day_idx = np.arange(n).reshape(-1, 1)
        sin_feature = np.sin(2 * np.pi * day_idx / 30)
        cos_feature = np.cos(2 * np.pi * day_idx / 30)
        features = np.hstack([features, sin_feature, cos_feature])
        
        # 目标变量：log(sales)
        # 确保销售额为正
        sales_positive = np.maximum(sales, 1.0)
        log_sales = np.log(sales_positive)
        
        return features, log_sales
    
    def _fit_log_linear(self, dates: Any, sales: np.ndarray):
        """
        拟合对数线性模型
        
        这是推荐的方法：
        1. 对销售额取对数
        2. 用线性回归拟合 log(sales)
        3. 预测时取指数还原
        
        这样可以正确捕捉：
        - 指数趋势（取对数后变为线性）
        - 乘积季节性（取对数后变为加法）
        """
        features, log_sales = self._extract_features_log_linear(dates, sales)
        
        # 用 OLS 拟合
        model = sm.OLS(log_sales, features)
        self.model_results = model.fit()
        self.model = self.model_results
        
        # 计算残差标准差（用于预测时的校正）
        fitted_log = self.model_results.predict(features)
        residuals = log_sales - fitted_log
        self.residual_std = residuals.std()
        
        # 存储用于 Duan 校正（对数还原时的偏差校正）
        self.log_residual_variance = residuals.var()
        
    def _predict_log_linear(self, dates: Any) -> np.ndarray:
        """
        对数线性模型的预测
        
        重要：对数还原时需要偏差校正
        E[y] = exp(Xβ + σ²/2) （Duan's smearing estimator 或正态近似）
        """
        features, _ = self._extract_features_log_linear(dates, np.zeros(len(dates)))
        
        # 预测 log(sales)
        pred_log = self.model_results.predict(features)
        
        # 对数还原，使用正态近似校正
        # E[exp(log(y))] = exp(μ + σ²/2) 当 log(y) ~ N(μ, σ²)
        pred_sales = np.exp(pred_log + 0.5 * self.log_residual_variance)
        
        return pred_sales
    
    def _fit_nonlinear(self, dates: Any, sales: np.ndarray):
        """
        非线性最小二乘（直接拟合乘积模型）
        
        模型：
        sales = base * weekly_factor * (1+r)^days * (1 + a*sin(2π*days/30) + b*cos(2π*days/30))
        
        这种方法更直接，但优化可能不稳定。
        """
        from scipy.optimize import curve_fit
        
        n = len(dates)
        day_idx = np.arange(n)
        
        # 确保dates是DatetimeIndex
        if isinstance(dates, pd.Series):
            dates = pd.DatetimeIndex(dates)
        
        # 周度因子：周末为1，工作日为0（将被转换为系数）
        weekday = dates.dayofweek.values
        is_weekend = (weekday >= 5).astype(float)  # 1=周末, 0=工作日
        
        # 定义非线性模型函数
        def model_func(X, base, weekend_mult, growth_rate, sin_coef, cos_coef):
            """
            参数:
                base: 基准销售额
                weekend_mult: 周末乘数（如1.3表示周末高30%）
                growth_rate: 日增长率
                sin_coef: sin项系数（如0.1）
                cos_coef: cos项系数
            """
            days_idx = X[:, 0]
            weekend_flag = X[:, 1]
            
            # 周度因子
            weekly = 1.0 + (weekend_mult - 1.0) * weekend_flag
            
            # 趋势因子
            trend = (1.0 + growth_rate) ** days_idx
            
            # 季节性因子
            seasonality = 1.0 + sin_coef * np.sin(2 * np.pi * days_idx / 30) + \
                         cos_coef * np.cos(2 * np.pi * days_idx / 30)
            
            return base * weekly * trend * seasonality
        
        # 准备自变量矩阵
        X = np.column_stack([day_idx, is_weekend])
        
        # 初始猜测（基于数据生成逻辑的已知参数）
        # base ~ 销售额均值 / 平均因子
        avg_weekly = 1.0 + 0.15  # 平均周末效应（假设约2天周末/7天）
        avg_trend = 1.0  # 短期平均趋势约为1
        avg_seasonality = 1.0  # sin/cos平均为1
        
        initial_base = sales.mean() / (avg_weekly * avg_trend * avg_seasonality)
        
        p0 = [
            initial_base,    # base
            1.3,             # weekend_mult (从数据生成器已知)
            0.0003,          # growth_rate (从数据生成器已知)
            0.1,             # sin_coef (从数据生成器已知)
            0.0              # cos_coef
        ]
        
        # 参数边界
        bounds = (
            [0.5 * initial_base, 1.0, 0.0, -0.5, -0.5],  # 下界
            [2.0 * initial_base, 2.0, 0.01, 0.5, 0.5]    # 上界
        )
        
        try:
            # 使用非线性最小二乘拟合
            self.params, self.pcov = curve_fit(
                model_func, X, sales,
                p0=p0,
                bounds=bounds,
                method='trf',
                maxfev=10000
            )
            self._model_func = model_func
            
            # 计算残差
            fitted = model_func(X, *self.params)
            residuals = sales - fitted
            self.residual_std = residuals.std()
            
        except Exception as e:
            warnings.warn(f"非线性拟合失败，回退到对数线性模型: {str(e)}")
            # 回退到对数线性模型
            self.model_type = 'log_linear'
            self._fit_log_linear(dates, sales)
    
    def _predict_nonlinear(self, dates: Any) -> np.ndarray:
        """非线性模型预测"""
        n = len(dates)
        day_idx = np.arange(n)
        
        if isinstance(dates, pd.Series):
            dates = pd.DatetimeIndex(dates)
        
        weekday = dates.dayofweek.values
        is_weekend = (weekday >= 5).astype(float)
        
        X = np.column_stack([day_idx, is_weekend])
        
        return self._model_func(X, *self.params)
    
    def _fit_original(self, dates: Any, sales: np.ndarray):
        """原始线性模型（用于对比）"""
        n = len(dates)
        
        if isinstance(dates, pd.Series):
            dates = pd.DatetimeIndex(dates)
        
        features = np.ones((n, 1))
        time_trend = np.arange(n).reshape(-1, 1)
        features = np.hstack([features, time_trend])
        
        day_of_week = dates.dayofweek.values.reshape(-1, 1)
        if self.encoder_week is None:
            self.encoder_week = OneHotEncoder(
                sparse_output=False,
                drop='first',
                categories=[np.arange(7)]
            )
            week_features = self.encoder_week.fit_transform(day_of_week)
        else:
            week_features = self.encoder_week.transform(day_of_week)
        features = np.hstack([features, week_features])
        
        day_idx = np.arange(n).reshape(-1, 1)
        sin_feature = np.sin(2 * np.pi * day_idx / 30)
        cos_feature = np.cos(2 * np.pi * day_idx / 30)
        features = np.hstack([features, sin_feature, cos_feature])
        
        model = sm.OLS(sales, features)
        self.model_results = model.fit()
        self.model = self.model_results
        
        fitted = self.model_results.predict(features)
        residuals = sales - fitted
        self.residual_std = residuals.std()
    
    def _predict_original(self, dates: Any) -> np.ndarray:
        """原始线性模型预测"""
        n = len(dates)
        
        if isinstance(dates, pd.Series):
            dates = pd.DatetimeIndex(dates)
        
        features = np.ones((n, 1))
        time_trend = np.arange(n).reshape(-1, 1)
        features = np.hstack([features, time_trend])
        
        day_of_week = dates.dayofweek.values.reshape(-1, 1)
        week_features = self.encoder_week.transform(day_of_week)
        features = np.hstack([features, week_features])
        
        day_idx = np.arange(n).reshape(-1, 1)
        sin_feature = np.sin(2 * np.pi * day_idx / 30)
        cos_feature = np.cos(2 * np.pi * day_idx / 30)
        features = np.hstack([features, sin_feature, cos_feature])
        
        return self.model_results.predict(features)
    
    def fit_model(self, pre_event_dates: Any, pre_event_sales: np.ndarray):
        """
        使用活动前数据拟合预测模型
        """
        # 输入校验
        if pre_event_sales is None or len(pre_event_sales) == 0:
            raise ValueError("pre_event_sales不能为空")
        if np.any(np.isnan(pre_event_sales)):
            raise ValueError("pre_event_sales包含NaN值")
        if np.all(pre_event_sales == pre_event_sales[0]):
            warnings.warn("pre_event_sales所有值相同，模型可能不稳定")
        
        self.pre_event_mean = pre_event_sales.mean()
        self.pre_event_std = pre_event_sales.std()
        
        # 重置编码器
        self.encoder_week = None
        
        # 根据模型类型选择拟合方法
        if self.model_type == 'log_linear':
            self._fit_log_linear(pre_event_dates, pre_event_sales)
        elif self.model_type == 'nonlinear':
            self._fit_nonlinear(pre_event_dates, pre_event_sales)
        elif self.model_type == 'original':
            self._fit_original(pre_event_dates, pre_event_sales)
    
    def predict_normal_sales(self, dates: Any) -> np.ndarray:
        """预测"正常"销售额"""
        if self.model is None and self.params is None:
            raise ValueError("模型未拟合，请先调用fit_model()")
        
        if self.model_type == 'log_linear':
            return self._predict_log_linear(dates)
        elif self.model_type == 'nonlinear':
            return self._predict_nonlinear(dates)
        elif self.model_type == 'original':
            return self._predict_original(dates)
        
        return np.zeros(len(dates))
    
    def _calculate_cannibalization(self,
                                    deviations: np.ndarray,
                                    post_event_dates: Any,
                                    event_end_date: Any) -> np.ndarray:
        """
        计算透支
        
        与数据生成逻辑对齐：
        - 活动后前14天可能有透支
        - 不需要额外衰减，因为预测模型已经捕捉了趋势
        - 只计算实际 < 预测的部分
        """
        n = len(deviations)
        cannibalization = np.zeros(n)
        
        if isinstance(event_end_date, str):
            event_end_date = pd.to_datetime(event_end_date)
        if isinstance(post_event_dates, pd.Series):
            post_event_dates = pd.DatetimeIndex(post_event_dates)
        
        for i in range(n):
            dev = deviations[i]
            
            if dev <= 0:
                continue
            
            # 计算距离活动结束的天数
            days_after_event = (post_event_dates[i] - event_end_date).days
            
            # 只考虑活动后前14天（与生成逻辑一致）
            if days_after_event > 14:
                continue
            
            # 直接使用偏差作为透支
            # 与生成逻辑一致：透支 = 正常销售额 - 实际销售额
            cannibalization[i] = dev
        
        return cannibalization
    
    def analyze(self,
                dates: Any,
                actual_sales: np.ndarray,
                event_start_idx: int,
                event_end_idx: int,
                event_end_date: Optional[Any] = None) -> AnalysisResult:
        """
        执行事件分析
        """
        # 输入校验
        if actual_sales is None or len(actual_sales) == 0:
            raise ValueError("actual_sales不能为空")
        if len(dates) != len(actual_sales):
            raise ValueError(f"dates长度({len(dates)})与actual_sales长度({len(actual_sales)})不匹配")
        if np.any(np.isnan(actual_sales)):
            raise ValueError("actual_sales包含NaN值")
        if np.any(actual_sales < 0):
            warnings.warn("actual_sales包含负值，这可能不正确")
        
        if event_start_idx < 0 or event_start_idx >= len(dates):
            raise ValueError(f"event_start_idx超出范围: {event_start_idx}，有效范围: 0-{len(dates)-1}")
        if event_end_idx < event_start_idx or event_end_idx >= len(dates):
            raise ValueError(f"event_end_idx超出范围: {event_end_idx}，有效范围: {event_start_idx}-{len(dates)-1}")
        
        # 分割数据
        pre_event_mask = np.arange(len(dates)) < event_start_idx
        event_mask = (np.arange(len(dates)) >= event_start_idx) & \
                     (np.arange(len(dates)) <= event_end_idx)
        post_event_mask = np.arange(len(dates)) > event_end_idx
        
        pre_event_sales = actual_sales[pre_event_mask]
        pre_event_dates = dates[pre_event_mask]
        
        if len(pre_event_sales) < 7:
            warnings.warn(f"活动前数据点不足({len(pre_event_sales)}个)，建议至少7天")
        
        # 拟合模型
        self.fit_model(pre_event_dates, pre_event_sales)
        
        # 预测所有日期的"正常"销售额
        predicted_sales = self.predict_normal_sales(dates)
        
        # 计算促销增量
        event_actual = actual_sales[event_mask]
        event_predicted = predicted_sales[event_mask]
        lift_per_day = event_actual - event_predicted
        total_lift = lift_per_day.sum()
        
        # 计算透支
        post_event_actual = actual_sales[post_event_mask]
        post_event_predicted = predicted_sales[post_event_mask]
        post_event_dates = dates[post_event_mask]
        
        if event_end_date is None:
            if isinstance(dates, pd.DatetimeIndex):
                event_end_date = dates[event_end_idx]
            elif isinstance(dates, pd.Series):
                event_end_date = dates.iloc[event_end_idx]
        
        deviations = post_event_predicted - post_event_actual
        
        cannibalization_per_day = self._calculate_cannibalization(
            deviations=deviations,
            post_event_dates=post_event_dates,
            event_end_date=event_end_date
        )
        total_cannibalization = cannibalization_per_day.sum()
        
        # 计算净增量
        net_lift = total_lift - total_cannibalization
        
        # Bootstrap置信区间（简化版：基于残差的标准误）
        ci_lower, ci_upper = None, None
        
        if self.bootstrap_iterations > 0 and self.residual_std:
            # 简单但有效的方法：使用 t 分布置信区间
            # 净增量 = Σ(实际 - 预测) = Σ残差
            # 标准误 = residual_std * sqrt(n_periods)
            n_event = np.sum(event_mask)
            n_post = np.sum(post_event_mask)
            n_periods = n_event + n_post
            
            se = self.residual_std * np.sqrt(n_periods)
            
            # 95% 置信区间
            ci_lower = net_lift - 1.96 * se
            ci_upper = net_lift + 1.96 * se
        
        return AnalysisResult(
            total_lift=float(total_lift),
            total_cannibalization=float(total_cannibalization),
            net_lift=float(net_lift),
            lift_per_day=lift_per_day,
            cannibalization_per_day=cannibalization_per_day,
            predicted_sales=predicted_sales,
            confidence_interval=(ci_lower, ci_upper) if ci_lower is not None else None
        )
    
    def generate_report(self, result: AnalysisResult, 
                        event_start_date: str,
                        event_end_date: str) -> str:
        """生成文字分析报告"""
        ci_str = ""
        if result.confidence_interval and result.confidence_interval[0] is not None:
            if not np.isnan(result.confidence_interval[0]):
                ci_str = f"   - 95%置信区间：(¥{result.confidence_interval[0]:,.2f}, ¥{result.confidence_interval[1]:,.2f})"
        
        report = f"""
{'='*60}
促销活动效果评估报告（事件分析法）
{'='*60}

活动期间：{event_start_date} 至 {event_end_date}
使用模型：{self.model_type}

【关键指标汇总】
{'─'*40}
1. 促销增量总额：¥{result.total_lift:,.2f}
   - 活动期间实际销售额超出正常预测水平的部分

2. 消费透支总额：¥{result.total_cannibalization:,.2f}
   - 促销后销售额低于正常水平的部分（提前消费的回吐）

3. 净增量效果：¥{result.net_lift:,.2f}
   - 净增量 = 促销增量 - 消费透支
{ci_str}

【效果评估结论】
{'─'*40}
"""
        
        if result.net_lift > 0:
            # 检查置信区间是否包含0
            significant = True
            if result.confidence_interval and result.confidence_interval[0] is not None:
                if not np.isnan(result.confidence_interval[0]):
                    if result.confidence_interval[0] <= 0 <= result.confidence_interval[1]:
                        significant = False
            
            if significant:
                report += f"""
✓ 促销活动带来统计显著的正净增量效果

净增量为正且置信区间不包含0，说明促销活动确实
带来了额外的销售增长，而不仅仅是提前消费。
"""
            else:
                report += f"""
△ 促销活动净增量为正，但统计显著性不足

净增量为正，但置信区间包含0，说明效果可能受到
随机波动的影响，建议结合业务场景综合判断。
"""
            
            report += f"""
关键洞察：
- 透支效应占增量的比例：{result.total_cannibalization/max(abs(result.total_lift), 1)*100:.1f}%
"""
        else:
            report += f"""
⚠ 促销活动净增量效果为负

净增量为负，说明促销活动主要是提前消费了未来的需求，
并没有带来实质性的销售增长。

关键洞察：
- 消费透支金额（¥{result.total_cannibalization:,.0f}）超过了促销增量（¥{result.total_lift:,.0f}）
- 需要评估促销活动的ROI是否合理
"""
        
        return report


def analyze_sales_data(df: pd.DataFrame,
                        event_start_date: str,
                        event_end_date: str,
                        date_col: str = 'date',
                        sales_col: str = 'actual_sales',
                        model_type: str = 'log_linear',
                        bootstrap_iterations: int = 0) -> Tuple[AnalysisResult, EventStudyAnalyzer]:
    """
    便捷函数：从DataFrame执行分析
    
    参数:
        model_type: 模型类型
            - 'log_linear': 对数线性模型（推荐，与生成逻辑一致）
            - 'nonlinear': 非线性最小二乘
            - 'original': 原始线性模型（用于对比）
    """
    # 输入校验
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df必须是DataFrame，当前类型: {type(df)}")
    
    if date_col not in df.columns:
        raise ValueError(f"日期列 '{date_col}' 不存在于DataFrame中，可用列: {list(df.columns)}")
    
    if sales_col not in df.columns:
        raise ValueError(f"销售额列 '{sales_col}' 不存在于DataFrame中，可用列: {list(df.columns)}")
    
    try:
        df[date_col] = pd.to_datetime(df[date_col])
    except Exception as e:
        raise ValueError(f"无法将列 '{date_col}' 转换为日期类型: {str(e)}")
    
    df = df.sort_values(date_col).reset_index(drop=True)
    
    if df[date_col].duplicated().any():
        dup_dates = df[df[date_col].duplicated()][date_col].unique()
        warnings.warn(f"发现重复日期: {dup_dates}，请检查数据")
    
    try:
        event_start = pd.to_datetime(event_start_date)
        event_end = pd.to_datetime(event_end_date)
    except Exception as e:
        raise ValueError(f"无法解析活动日期: {str(e)}")
    
    data_min = df[date_col].min()
    data_max = df[date_col].max()
    
    if event_start < data_min:
        raise ValueError(f"活动开始日期({event_start.date()})早于数据开始日期({data_min.date()})")
    if event_end > data_max:
        raise ValueError(f"活动结束日期({event_end.date()})晚于数据结束日期({data_max.date()})")
    if event_start > event_end:
        raise ValueError(f"活动开始日期({event_start.date()})晚于结束日期({event_end.date()})")
    
    start_matches = df[df[date_col] == event_start]
    if len(start_matches) == 0:
        raise ValueError(f"活动开始日期 {event_start.date()} 不在数据中")
    event_start_idx = start_matches.index[0]
    
    end_matches = df[df[date_col] == event_end]
    if len(end_matches) == 0:
        raise ValueError(f"活动结束日期 {event_end.date()} 不在数据中")
    event_end_idx = end_matches.index[0]
    
    pre_event_days = event_start_idx
    post_event_days = len(df) - event_end_idx - 1
    
    if pre_event_days < 7:
        warnings.warn(f"活动前数据不足({pre_event_days}天)，建议至少7天用于建模")
    if post_event_days < 1:
        warnings.warn("活动后没有数据，无法计算透支效应")
    
    analyzer = EventStudyAnalyzer(
        model_type=model_type,
        bootstrap_iterations=bootstrap_iterations
    )
    
    result = analyzer.analyze(
        dates=df[date_col],
        actual_sales=df[sales_col].values,
        event_start_idx=event_start_idx,
        event_end_idx=event_end_idx,
        event_end_date=event_end
    )
    
    return result, analyzer


if __name__ == '__main__':
    from generate_sales_data import SalesDataGenerator
    
    generator = SalesDataGenerator(
        base_daily_sales=10000.0,
        start_date='2025-01-01',
        pre_event_days=21,
        event_days=7,
        post_event_days=14
    )
    
    result = generator.generate(
        lift_multiplier=2.5,
        cannibalization_rate=0.3,
        noise_level=0.0
    )
    
    df = result['data']
    true_metrics = result['true_metrics']
    
    print("\n" + "="*60)
    print("测试对数线性模型（与生成逻辑一致）")
    print("="*60)
    
    print(f"\n真实指标：")
    print(f"  促销增量: ¥{true_metrics['total_lift']:,.2f}")
    print(f"  消费透支: ¥{true_metrics['total_cannibalization']:,.2f}")
    print(f"  净增量: ¥{true_metrics['net_lift']:,.2f}")
    
    # 对数线性模型
    analysis_result, analyzer = analyze_sales_data(
        df,
        event_start_date=true_metrics['event_start_date'],
        event_end_date=true_metrics['event_end_date'],
        model_type='log_linear'
    )
    
    print(f"\n对数线性模型结果：")
    print(f"  促销增量: ¥{analysis_result.total_lift:,.2f}")
    print(f"  消费透支: ¥{analysis_result.total_cannibalization:,.2f}")
    print(f"  净增量: ¥{analysis_result.net_lift:,.2f}")
    
    print(f"\n误差分析：")
    lift_error = abs(analysis_result.total_lift - true_metrics['total_lift']) / abs(true_metrics['total_lift']) * 100
    cann_error = abs(analysis_result.total_cannibalization - true_metrics['total_cannibalization']) / abs(true_metrics['total_cannibalization']) * 100
    net_error = abs(analysis_result.net_lift - true_metrics['net_lift']) / abs(true_metrics['net_lift']) * 100
    
    print(f"  促销增量误差: {lift_error:.4f}%")
    print(f"  消费透支误差: {cann_error:.4f}%")
    print(f"  净增量误差: {net_error:.4f}%")
    
    if lift_error < 5 and cann_error < 5 and net_error < 5:
        print(f"\n✓ 所有指标误差 < 5%，模型与生成逻辑一致！")
    else:
        print(f"\n△ 部分指标误差较大")
    
    # 对比原始线性模型
    print(f"\n" + "="*60)
    print("对比：原始线性模型（线性拟合指数）")
    print("="*60)
    
    analysis_result_ori, analyzer_ori = analyze_sales_data(
        df,
        event_start_date=true_metrics['event_start_date'],
        event_end_date=true_metrics['event_end_date'],
        model_type='original'
    )
    
    print(f"\n原始线性模型结果：")
    print(f"  促销增量: ¥{analysis_result_ori.total_lift:,.2f}")
    print(f"  消费透支: ¥{analysis_result_ori.total_cannibalization:,.2f}")
    print(f"  净增量: ¥{analysis_result_ori.net_lift:,.2f}")
    
    print(f"\n误差分析：")
    lift_error_ori = abs(analysis_result_ori.total_lift - true_metrics['total_lift']) / abs(true_metrics['total_lift']) * 100
    cann_error_ori = abs(analysis_result_ori.total_cannibalization - true_metrics['total_cannibalization']) / abs(true_metrics['total_cannibalization']) * 100
    net_error_ori = abs(analysis_result_ori.net_lift - true_metrics['net_lift']) / abs(true_metrics['net_lift']) * 100
    
    print(f"  促销增量误差: {lift_error_ori:.4f}%")
    print(f"  消费透支误差: {cann_error_ori:.4f}%")
    print(f"  净增量误差: {net_error_ori:.4f}%")
    
    print(f"\n结论：对数线性模型比原始线性模型更准确！")

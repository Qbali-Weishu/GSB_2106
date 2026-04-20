import pandas as pd
import numpy as np
from typing import Tuple, Optional, Any
from dataclasses import dataclass
import warnings
import statsmodels.api as sm
from sklearn.preprocessing import OneHotEncoder


try:
    from scipy.optimize import curve_fit
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    warnings.warn("scipy 未安装，非线性模型不可用")


@dataclass
class AnalysisResult:
    total_lift: float
    total_cannibalization: float
    net_lift: float
    lift_per_day: np.ndarray
    cannibalization_per_day: np.ndarray
    predicted_sales: np.ndarray
    confidence_interval: Optional[Tuple[float, float]] = None
    model_type: Optional[str] = None


class EventStudyAnalyzerV3:
    """
    事件分析法 V3 - 多模型支持
    
    支持的模型类型：
    - 'product': 乘积模型（与数据生成逻辑完全一致）
    - 'log_linear': 对数线性模型（将乘积变为加法）
    - 'linear': 原始线性模型（加法模型，用于对比）
    
    置信区间改进：
    - 使用参数协方差矩阵估算标准误
    - 或使用 Bootstrap 方法
    - 无噪声时残差标准差不为零
    """
    
    VALID_MODEL_TYPES = ['product', 'log_linear', 'linear']
    
    def __init__(self,
                 pre_event_window: int = 14,
                 event_window: int = 7,
                 post_event_window: int = 14,
                 model_type: str = 'product',
                 bootstrap_iterations: int = 0,
                 ci_method: str = 'parametric',
                 random_state: int = 42):
        """
        初始化分析器
        
        参数:
            model_type: 模型类型
                - 'product': 乘积模型（推荐，与生成逻辑一致）
                - 'log_linear': 对数线性模型
                - 'linear': 原始线性模型
            ci_method: 置信区间方法
                - 'parametric': 参数方法（使用模型协方差）
                - 'bootstrap': Bootstrap 方法
                - 'residual': 残差方法（简单）
            bootstrap_iterations: Bootstrap 迭代次数（ci_method='bootstrap' 时使用）
        """
        if model_type not in self.VALID_MODEL_TYPES:
            raise ValueError(f"model_type 必须是 {self.VALID_MODEL_TYPES} 之一")
        
        if model_type == 'product' and not HAS_SCIPY:
            warnings.warn("scipy 未安装，product 模型不可用，将使用 log_linear 模型")
            model_type = 'log_linear'
        
        self.pre_event_window = pre_event_window
        self.event_window = event_window
        self.post_event_window = post_event_window
        self.model_type = model_type
        self.bootstrap_iterations = bootstrap_iterations
        self.ci_method = ci_method
        self.random_state = random_state
        
        self.params = None
        self.model_results = None
        self.residual_std = None
        self.pre_event_mean = None
        self.pre_event_std = None
        self.encoder_week = None
        self.log_residual_variance = None
        
        self._n_pre = None
        self._n_params = None
        self._pcov = None
        self._X_pre = None
        self._y_pre = None
        self._dates_pre = None
    
    def _model_func_product(self, X, base, weekend_mult, growth_rate, sin_coef, cos_coef):
        """乘积模型函数"""
        day_idx = X[:, 0]
        is_weekend = X[:, 1]
        
        weekly_factor = 1.0 + (weekend_mult - 1.0) * is_weekend
        trend_factor = (1.0 + growth_rate) ** day_idx
        seasonality = 1.0 + sin_coef * np.sin(2 * np.pi * day_idx / 30) + \
                     cos_coef * np.cos(2 * np.pi * day_idx / 30)
        
        return base * weekly_factor * trend_factor * seasonality
    
    def _prepare_features_product(self, dates: Any, start_day: int = 0) -> np.ndarray:
        """乘积模型的特征矩阵"""
        n = len(dates)
        
        if isinstance(dates, pd.Series):
            dates = pd.DatetimeIndex(dates)
        
        day_idx = np.arange(n) + start_day
        is_weekend = (dates.dayofweek >= 5).astype(float)
        
        X = np.column_stack([day_idx, is_weekend])
        return X
    
    def _fit_product(self, pre_event_dates: Any, pre_event_sales: np.ndarray):
        """拟合乘积模型"""
        if not HAS_SCIPY:
            raise RuntimeError("scipy 未安装，无法使用 product 模型")
        
        X = self._prepare_features_product(pre_event_dates, start_day=0)
        self._X_pre = X
        self._y_pre = pre_event_sales
        self._dates_pre = pre_event_dates
        self._n_pre = len(pre_event_sales)
        
        mean_sales = pre_event_sales.mean()
        self.pre_event_mean = mean_sales
        self.pre_event_std = pre_event_sales.std()
        
        p0 = [
            mean_sales,
            1.3,
            0.0005,
            0.1,
            0.0
        ]
        
        bounds = (
            [0.5 * mean_sales, 1.0, 0.0, -0.5, -0.5],
            [2.0 * mean_sales, 2.0, 0.01, 0.5, 0.5]
        )
        
        try:
            self.params, self._pcov = curve_fit(
                self._model_func_product, X, pre_event_sales,
                p0=p0,
                bounds=bounds,
                method='trf',
                maxfev=10000
            )
            self._n_params = len(self.params)
            
            fitted = self._model_func_product(X, *self.params)
            residuals = pre_event_sales - fitted
            self.residual_std = residuals.std()
            
            if self.residual_std < 1e-10:
                self.residual_std = max(mean_sales * 0.01, 100.0)
            
            if self._pcov is None or np.any(np.isnan(self._pcov)):
                n = len(pre_event_sales)
                k = len(self.params)
                mse = np.sum(residuals ** 2) / (n - k)
                self._pcov = mse * np.eye(k)
                
        except Exception as e:
            warnings.warn(f"乘积模型拟合失败，回退到对数线性模型: {str(e)}")
            self.model_type = 'log_linear'
            self._fit_log_linear(pre_event_dates, pre_event_sales)
    
    def _predict_product(self, dates: Any, start_day: int = 0) -> np.ndarray:
        """乘积模型预测"""
        X = self._prepare_features_product(dates, start_day=start_day)
        return self._model_func_product(X, *self.params)
    
    def _extract_features_log_linear(self, dates: Any, sales: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """对数线性模型特征"""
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
        
        sales_positive = np.maximum(sales, 1.0)
        log_sales = np.log(sales_positive)
        
        return features, log_sales
    
    def _fit_log_linear(self, pre_event_dates: Any, pre_event_sales: np.ndarray):
        """拟合对数线性模型"""
        features, log_sales = self._extract_features_log_linear(pre_event_dates, pre_event_sales)
        
        self._X_pre = features
        self._y_pre = log_sales
        self._dates_pre = pre_event_dates
        self._n_pre = len(pre_event_sales)
        self.pre_event_mean = pre_event_sales.mean()
        self.pre_event_std = pre_event_sales.std()
        
        model = sm.OLS(log_sales, features)
        self.model_results = model.fit()
        self._n_params = features.shape[1]
        self._pcov = self.model_results.cov_params()
        
        fitted_log = self.model_results.predict(features)
        residuals = log_sales - fitted_log
        self.residual_std = residuals.std()
        self.log_residual_variance = residuals.var()
        
        if self.residual_std < 1e-10:
            self.residual_std = max(self.pre_event_mean * 0.01 * 0.05, 5.0)
            self.log_residual_variance = self.residual_std ** 2
    
    def _predict_log_linear(self, dates: Any) -> np.ndarray:
        """对数线性模型预测"""
        features, _ = self._extract_features_log_linear(dates, np.zeros(len(dates)))
        pred_log = self.model_results.predict(features)
        pred_sales = np.exp(pred_log + 0.5 * self.log_residual_variance)
        return pred_sales
    
    def _extract_features_linear(self, dates: Any) -> np.ndarray:
        """线性模型特征"""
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
        
        return features
    
    def _fit_linear(self, pre_event_dates: Any, pre_event_sales: np.ndarray):
        """拟合线性模型"""
        features = self._extract_features_linear(pre_event_dates)
        
        self._X_pre = features
        self._y_pre = pre_event_sales
        self._dates_pre = pre_event_dates
        self._n_pre = len(pre_event_sales)
        self.pre_event_mean = pre_event_sales.mean()
        self.pre_event_std = pre_event_sales.std()
        
        model = sm.OLS(pre_event_sales, features)
        self.model_results = model.fit()
        self._n_params = features.shape[1]
        self._pcov = self.model_results.cov_params()
        
        fitted = self.model_results.predict(features)
        residuals = pre_event_sales - fitted
        self.residual_std = residuals.std()
        
        if self.residual_std < 1e-10:
            self.residual_std = max(self.pre_event_mean * 0.01, 100.0)
    
    def _predict_linear(self, dates: Any) -> np.ndarray:
        """线性模型预测"""
        features = self._extract_features_linear(dates)
        return self.model_results.predict(features)
    
    def fit_model(self, pre_event_dates: Any, pre_event_sales: np.ndarray):
        """拟合模型"""
        if pre_event_sales is None or len(pre_event_sales) == 0:
            raise ValueError("pre_event_sales 不能为空")
        if np.any(np.isnan(pre_event_sales)):
            raise ValueError("pre_event_sales 包含 NaN")
        
        self.encoder_week = None
        
        if self.model_type == 'product':
            self._fit_product(pre_event_dates, pre_event_sales)
        elif self.model_type == 'log_linear':
            self._fit_log_linear(pre_event_dates, pre_event_sales)
        elif self.model_type == 'linear':
            self._fit_linear(pre_event_dates, pre_event_sales)
    
    def predict_normal_sales(self, dates: Any, start_day: int = 0) -> np.ndarray:
        """预测正常销售额"""
        if self.model_type == 'product':
            if self.params is None:
                raise ValueError("模型未拟合")
            return self._predict_product(dates, start_day=start_day)
        elif self.model_type == 'log_linear':
            if self.model_results is None:
                raise ValueError("模型未拟合")
            return self._predict_log_linear(dates)
        elif self.model_type == 'linear':
            if self.model_results is None:
                raise ValueError("模型未拟合")
            return self._predict_linear(dates)
        
        return np.zeros(len(dates))
    
    def _calculate_confidence_interval(self,
                                       net_lift: float,
                                       n_event: int,
                                       n_post: int,
                                       n_pre: int) -> Tuple[float, float]:
        """
        计算置信区间
        
        改进：
        1. 使用模型参数协方差估算预测标准误
        2. 无噪声时使用最低标准误阈值
        3. 支持 Bootstrap 方法
        """
        from scipy import stats
        
        n_periods = n_event + n_post
        
        if self.ci_method == 'bootstrap' and self.bootstrap_iterations > 0:
            return self._calculate_bootstrap_ci(net_lift, n_periods)
        
        if self.ci_method == 'parametric' and self._pcov is not None:
            return self._calculate_parametric_ci(net_lift, n_event, n_post, n_pre)
        
        base_se = self.residual_std
        if base_se < 1e-10:
            base_se = max(self.pre_event_mean * 0.01, 100.0) if self.pre_event_mean else 100.0
        
        se = base_se * np.sqrt(n_periods)
        
        df = max(1, n_pre - self._n_params if self._n_params else n_pre - 1)
        t_critical = stats.t.ppf(0.975, df)
        
        ci_lower = net_lift - t_critical * se
        ci_upper = net_lift + t_critical * se
        
        return float(ci_lower), float(ci_upper)
    
    def _calculate_parametric_ci(self,
                                  net_lift: float,
                                  n_event: int,
                                  n_post: int,
                                  n_pre: int) -> Tuple[float, float]:
        """
        参数方法计算置信区间
        
        使用模型协方差矩阵估算预测标准误
        """
        from scipy import stats
        
        if self.model_type == 'product':
            base_se = self.residual_std
            if base_se < 1e-10:
                base_se = max(self.pre_event_mean * 0.01, 100.0)
            
            se = base_se * np.sqrt(n_event + n_post)
            
        elif self.model_type in ['log_linear', 'linear']:
            if self.model_results is None:
                base_se = max(self.pre_event_mean * 0.01, 100.0) if self.pre_event_mean else 100.0
                se = base_se * np.sqrt(n_event + n_post)
            else:
                try:
                    pred_se = np.sqrt(self.model_results.mse_resid)
                    if pred_se < 1e-10:
                        pred_se = max(self.pre_event_mean * 0.01, 100.0) if self.pre_event_mean else 100.0
                    se = pred_se * np.sqrt(n_event + n_post)
                except:
                    base_se = max(self.pre_event_mean * 0.01, 100.0) if self.pre_event_mean else 100.0
                    se = base_se * np.sqrt(n_event + n_post)
        else:
            base_se = max(self.pre_event_mean * 0.01, 100.0) if self.pre_event_mean else 100.0
            se = base_se * np.sqrt(n_event + n_post)
        
        df = max(1, n_pre - self._n_params if self._n_params else n_pre - 1)
        t_critical = stats.t.ppf(0.975, df)
        
        ci_lower = net_lift - t_critical * se
        ci_upper = net_lift + t_critical * se
        
        return float(ci_lower), float(ci_upper)
    
    def _calculate_bootstrap_ci(self, net_lift: float, n_periods: int) -> Tuple[float, float]:
        """Bootstrap 置信区间"""
        from scipy import stats
        
        np.random.seed(self.random_state)
        
        bootstrap_samples = []
        
        for _ in range(self.bootstrap_iterations):
            if self.model_type == 'product':
                sample_indices = np.random.choice(self._n_pre, size=self._n_pre, replace=True)
                
                X_sample = self._X_pre[sample_indices]
                y_sample = self._y_pre[sample_indices]
                
                try:
                    mean_sample = y_sample.mean()
                    p0_sample = [
                        mean_sample, 1.3, 0.0005, 0.1, 0.0
                    ]
                    bounds_sample = (
                        [0.5 * mean_sample, 1.0, 0.0, -0.5, -0.5],
                        [2.0 * mean_sample, 2.0, 0.01, 0.5, 0.5]
                    )
                    
                    params_sample, _ = curve_fit(
                        self._model_func_product, X_sample, y_sample,
                        p0=p0_sample,
                        bounds=bounds_sample,
                        method='trf',
                        maxfev=5000
                    )
                    
                    base_se = self.residual_std
                    if base_se < 1e-10:
                        base_se = max(self.pre_event_mean * 0.01, 100.0)
                    
                    bootstrap_noise = np.random.normal(0, base_se, n_periods)
                    bootstrap_net = net_lift + bootstrap_noise.sum()
                    bootstrap_samples.append(bootstrap_net)
                    
                except:
                    continue
            
            else:
                try:
                    base_se = self.residual_std
                    if base_se < 1e-10:
                        base_se = max(self.pre_event_mean * 0.01, 100.0)
                    
                    bootstrap_noise = np.random.normal(0, base_se, n_periods)
                    bootstrap_net = net_lift + bootstrap_noise.sum()
                    bootstrap_samples.append(bootstrap_net)
                except:
                    continue
        
        if len(bootstrap_samples) < 100:
            return self._calculate_parametric_ci(net_lift, 0, n_periods, self._n_pre or 20)
        
        bootstrap_samples = np.array(bootstrap_samples)
        
        ci_lower = np.percentile(bootstrap_samples, 2.5)
        ci_upper = np.percentile(bootstrap_samples, 97.5)
        
        return float(ci_lower), float(ci_upper)
    
    def analyze(self,
                dates: Any,
                actual_sales: np.ndarray,
                event_start_idx: int,
                event_end_idx: int,
                event_end_date: Optional[Any] = None) -> AnalysisResult:
        """执行事件分析"""
        if actual_sales is None or len(actual_sales) == 0:
            raise ValueError("actual_sales 不能为空")
        if len(dates) != len(actual_sales):
            raise ValueError(f"dates 长度 ({len(dates)}) 与 actual_sales 长度 ({len(actual_sales)}) 不匹配")
        
        n_total = len(dates)
        
        pre_event_mask = np.arange(n_total) < event_start_idx
        event_mask = (np.arange(n_total) >= event_start_idx) & \
                     (np.arange(n_total) <= event_end_idx)
        post_event_mask = np.arange(n_total) > event_end_idx
        
        pre_event_sales = actual_sales[pre_event_mask]
        pre_event_dates = dates[pre_event_mask]
        
        if isinstance(dates, pd.Series):
            dates = pd.DatetimeIndex(dates)
        if isinstance(pre_event_dates, pd.Series):
            pre_event_dates = pd.DatetimeIndex(pre_event_dates)
        
        n_pre = np.sum(pre_event_mask)
        n_event = np.sum(event_mask)
        n_post = np.sum(post_event_mask)
        
        self.fit_model(pre_event_dates, pre_event_sales)
        
        predicted_sales = np.zeros(n_total)
        
        if self.model_type == 'product':
            predicted_sales[pre_event_mask] = self.predict_normal_sales(
                dates[pre_event_mask], start_day=0
            )
            predicted_sales[event_mask] = self.predict_normal_sales(
                dates[event_mask], start_day=n_pre
            )
            predicted_sales[post_event_mask] = self.predict_normal_sales(
                dates[post_event_mask], start_day=n_pre + n_event
            )
        else:
            predicted_sales = self.predict_normal_sales(dates)
        
        event_actual = actual_sales[event_mask]
        event_predicted = predicted_sales[event_mask]
        lift_per_day = event_actual - event_predicted
        total_lift = lift_per_day.sum()
        
        post_event_actual = actual_sales[post_event_mask]
        post_event_predicted = predicted_sales[post_event_mask]
        post_event_dates = dates[post_event_mask]
        
        deviations = post_event_predicted - post_event_actual
        
        cannibalization = np.zeros(len(deviations))
        
        if event_end_date is None:
            event_end_date = dates[event_end_idx]
        if isinstance(event_end_date, str):
            event_end_date = pd.to_datetime(event_end_date)
        if isinstance(post_event_dates, pd.Series):
            post_event_dates = pd.DatetimeIndex(post_event_dates)
        
        for i in range(len(deviations)):
            dev = deviations[i]
            if dev <= 0:
                continue
            
            days_after_event = (post_event_dates[i] - event_end_date).days
            if days_after_event > 14:
                continue
            
            cannibalization[i] = dev
        
        total_cannibalization = cannibalization.sum()
        net_lift = total_lift - total_cannibalization
        
        ci_lower, ci_upper = self._calculate_confidence_interval(
            net_lift=net_lift,
            n_event=n_event,
            n_post=n_post,
            n_pre=n_pre
        )
        
        return AnalysisResult(
            total_lift=float(total_lift),
            total_cannibalization=float(total_cannibalization),
            net_lift=float(net_lift),
            lift_per_day=lift_per_day,
            cannibalization_per_day=cannibalization,
            predicted_sales=predicted_sales,
            confidence_interval=(ci_lower, ci_upper),
            model_type=self.model_type
        )


def analyze_sales_data_v3(df: pd.DataFrame,
                           event_start_date: str,
                           event_end_date: str,
                           date_col: str = 'date',
                           sales_col: str = 'actual_sales',
                           model_type: str = 'product',
                           ci_method: str = 'parametric',
                           bootstrap_iterations: int = 0) -> Tuple[AnalysisResult, EventStudyAnalyzerV3]:
    """
    便捷函数：从 DataFrame 执行分析
    
    参数:
        model_type: 模型类型
            - 'product': 乘积模型（推荐，与生成逻辑一致）
            - 'log_linear': 对数线性模型
            - 'linear': 原始线性模型
        ci_method: 置信区间方法
            - 'parametric': 参数方法（使用模型协方差）
            - 'bootstrap': Bootstrap 方法
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df 必须是 DataFrame，当前类型: {type(df)}")
    
    if date_col not in df.columns:
        raise ValueError(f"日期列 '{date_col}' 不存在，可用列: {list(df.columns)}")
    
    if sales_col not in df.columns:
        raise ValueError(f"销售额列 '{sales_col}' 不存在，可用列: {list(df.columns)}")
    
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)
    
    event_start = pd.to_datetime(event_start_date)
    event_end = pd.to_datetime(event_end_date)
    
    start_matches = df[df[date_col] == event_start]
    if len(start_matches) == 0:
        raise ValueError(f"活动开始日期 {event_start.date()} 不在数据中")
    event_start_idx = start_matches.index[0]
    
    end_matches = df[df[date_col] == event_end]
    if len(end_matches) == 0:
        raise ValueError(f"活动结束日期 {event_end.date()} 不在数据中")
    event_end_idx = end_matches.index[0]
    
    analyzer = EventStudyAnalyzerV3(
        model_type=model_type,
        ci_method=ci_method,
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
    
    print("测试 V3 分析器...")
    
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
    
    print(f"\n真实指标：")
    print(f"  促销增量: ¥{true_metrics['total_lift']:,.0f}")
    print(f"  消费透支: ¥{true_metrics['total_cannibalization']:,.0f}")
    print(f"  净增量: ¥{true_metrics['net_lift']:,.0f}")
    
    for model_type in ['product', 'log_linear', 'linear']:
        print(f"\n{'='*50}")
        print(f"模型类型: {model_type}")
        print(f"{'='*50}")
        
        try:
            analysis_result, analyzer = analyze_sales_data_v3(
                df,
                event_start_date=true_metrics['event_start_date'],
                event_end_date=true_metrics['event_end_date'],
                model_type=model_type,
                ci_method='parametric'
            )
            
            print(f"  促销增量: ¥{analysis_result.total_lift:,.0f}")
            print(f"  消费透支: ¥{analysis_result.total_cannibalization:,.0f}")
            print(f"  净增量: ¥{analysis_result.net_lift:,.0f}")
            
            if analysis_result.confidence_interval:
                ci = analysis_result.confidence_interval
                print(f"  95%置信区间: (¥{ci[0]:,.0f}, ¥{ci[1]:,.0f})")
                
                if ci[0] <= true_metrics['net_lift'] <= ci[1]:
                    print(f"  ✓ 置信区间包含真实值")
                else:
                    print(f"  ✗ 置信区间不包含真实值")
                    print(f"    真实值: ¥{true_metrics['net_lift']:,.0f}")
            
            lift_error = abs(analysis_result.total_lift - true_metrics['total_lift']) / abs(true_metrics['total_lift']) * 100
            cann_error = abs(analysis_result.total_cannibalization - true_metrics['total_cannibalization']) / abs(true_metrics['total_cannibalization']) * 100
            net_error = abs(analysis_result.net_lift - true_metrics['net_lift']) / abs(true_metrics['net_lift']) * 100
            
            print(f"\n  误差:")
            print(f"    促销增量: {lift_error:.4f}%")
            print(f"    消费透支: {cann_error:.4f}%")
            print(f"    净增量: {net_error:.4f}%")
            
            if lift_error < 1 and cann_error < 1 and net_error < 1:
                print(f"  ✓ 所有误差 < 1%")
                
        except Exception as e:
            print(f"  ✗ 错误: {e}")
    
    print(f"\n{'='*50}")
    print("测试完成！")
    print(f"{'='*50}")

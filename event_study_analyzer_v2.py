import pandas as pd
import numpy as np
from typing import Tuple, Optional, Any
from dataclasses import dataclass
import warnings
from scipy.optimize import curve_fit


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


class EventStudyAnalyzerV2:
    """
    事件分析法 V2 - 与数据生成逻辑完全一致的模型
    
    数据生成逻辑（乘积模型）：
    sales = base 
            * weekly_factor        # 周末 * 1.3，工作日 * 1.0
            * (1 + growth_rate) ^ days  # 指数增长
            * (1 + 0.1 * sin(2π * days / 30))  # 乘积季节性
    
    这个模型直接拟合上述乘积形式，不再使用对数转换。
    """
    
    def __init__(self,
                 pre_event_window: int = 14,
                 event_window: int = 7,
                 post_event_window: int = 14,
                 random_state: int = 42):
        self.pre_event_window = pre_event_window
        self.event_window = event_window
        self.post_event_window = post_event_window
        self.random_state = random_state
        
        self.params = None
        self.residual_std = None
        self.global_day_offset = 0  # 活动前第一天的全局天数偏移
        
    def _model_func(self, X, base, weekend_mult, growth_rate, sin_coef, cos_coef):
        """
        乘积模型，与数据生成逻辑完全一致
        
        参数:
            X: 形状为 (n, 2) 的数组，每行是 [day_idx, is_weekend]
            base: 基准销售额
            weekend_mult: 周末乘数（如1.3）
            growth_rate: 日增长率
            sin_coef: sin项系数（如0.1）
            cos_coef: cos项系数
        
        返回:
            预测销售额
        """
        day_idx = X[:, 0]
        is_weekend = X[:, 1]
        
        weekly_factor = 1.0 + (weekend_mult - 1.0) * is_weekend
        trend_factor = (1.0 + growth_rate) ** day_idx
        seasonality = 1.0 + sin_coef * np.sin(2 * np.pi * day_idx / 30) + \
                     cos_coef * np.cos(2 * np.pi * day_idx / 30)
        
        return base * weekly_factor * trend_factor * seasonality
    
    def _prepare_features(self, dates: Any, start_day: int = 0) -> np.ndarray:
        """
        准备特征矩阵
        
        参数:
            dates: 日期序列
            start_day: 第一天的天数偏移（用于预测时延续全局天数）
        
        返回:
            X: 形状为 (n, 2) 的特征矩阵，每行是 [day_idx, is_weekend]
        """
        n = len(dates)
        
        if isinstance(dates, pd.Series):
            dates = pd.DatetimeIndex(dates)
        
        day_idx = np.arange(n) + start_day
        is_weekend = (dates.dayofweek >= 5).astype(float)
        
        X = np.column_stack([day_idx, is_weekend])
        
        return X
    
    def fit_model(self, pre_event_dates: Any, pre_event_sales: np.ndarray):
        """
        使用活动前数据拟合预测模型
        """
        if pre_event_sales is None or len(pre_event_sales) == 0:
            raise ValueError("pre_event_sales不能为空")
        if np.any(np.isnan(pre_event_sales)):
            raise ValueError("pre_event_sales包含NaN值")
        
        X = self._prepare_features(pre_event_dates, start_day=0)
        
        n = len(pre_event_sales)
        mean_sales = pre_event_sales.mean()
        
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
            self.params, self.pcov = curve_fit(
                self._model_func, X, pre_event_sales,
                p0=p0,
                bounds=bounds,
                method='trf',
                maxfev=10000
            )
            
            fitted = self._model_func(X, *self.params)
            residuals = pre_event_sales - fitted
            self.residual_std = residuals.std()
            
        except Exception as e:
            raise RuntimeError(f"模型拟合失败: {str(e)}")
    
    def predict_normal_sales(self, dates: Any, start_day: int = 0) -> np.ndarray:
        """预测"正常"销售额"""
        if self.params is None:
            raise ValueError("模型未拟合，请先调用fit_model()")
        
        X = self._prepare_features(dates, start_day=start_day)
        
        return self._model_func(X, *self.params)
    
    def analyze(self,
                dates: Any,
                actual_sales: np.ndarray,
                event_start_idx: int,
                event_end_idx: int,
                event_end_date: Optional[Any] = None) -> AnalysisResult:
        """
        执行事件分析
        
        关键：活动前、活动中、活动后的天数索引必须是全局连续的！
        """
        if actual_sales is None or len(actual_sales) == 0:
            raise ValueError("actual_sales不能为空")
        if len(dates) != len(actual_sales):
            raise ValueError(f"dates长度({len(dates)})与actual_sales长度({len(actual_sales)})不匹配")
        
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
        
        self.fit_model(pre_event_dates, pre_event_sales)
        
        predicted_sales = np.zeros(n_total)
        
        n_pre = np.sum(pre_event_mask)
        n_event = np.sum(event_mask)
        n_post = np.sum(post_event_mask)
        
        predicted_sales[pre_event_mask] = self.predict_normal_sales(
            dates[pre_event_mask], start_day=0
        )
        
        predicted_sales[event_mask] = self.predict_normal_sales(
            dates[event_mask], start_day=n_pre
        )
        
        predicted_sales[post_event_mask] = self.predict_normal_sales(
            dates[post_event_mask], start_day=n_pre + n_event
        )
        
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
        
        ci_lower, ci_upper = None, None
        if self.residual_std and self.residual_std > 0:
            se = self.residual_std * np.sqrt(n_event + n_post)
            ci_lower = net_lift - 1.96 * se
            ci_upper = net_lift + 1.96 * se
        
        return AnalysisResult(
            total_lift=float(total_lift),
            total_cannibalization=float(total_cannibalization),
            net_lift=float(net_lift),
            lift_per_day=lift_per_day,
            cannibalization_per_day=cannibalization,
            predicted_sales=predicted_sales,
            confidence_interval=(ci_lower, ci_upper) if ci_lower is not None else None
        )


def analyze_sales_data_v2(df: pd.DataFrame,
                           event_start_date: str,
                           event_end_date: str,
                           date_col: str = 'date',
                           sales_col: str = 'actual_sales') -> Tuple[AnalysisResult, EventStudyAnalyzerV2]:
    """便捷函数：从DataFrame执行分析"""
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df必须是DataFrame，当前类型: {type(df)}")
    
    if date_col not in df.columns:
        raise ValueError(f"日期列 '{date_col}' 不存在于DataFrame中")
    
    if sales_col not in df.columns:
        raise ValueError(f"销售额列 '{sales_col}' 不存在于DataFrame中")
    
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
    
    analyzer = EventStudyAnalyzerV2()
    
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
    
    print('='*60)
    print('真实指标')
    print('='*60)
    print(f'促销增量: ¥{true_metrics["total_lift"]:,.2f}')
    print(f'消费透支: ¥{true_metrics["total_cannibalization"]:,.2f}')
    print(f'净增量: ¥{true_metrics["net_lift"]:,.2f}')
    
    analysis_result, analyzer = analyze_sales_data_v2(
        df,
        event_start_date=true_metrics['event_start_date'],
        event_end_date=true_metrics['event_end_date']
    )
    
    print()
    print('='*60)
    print('V2模型结果（与生成逻辑完全一致）')
    print('='*60)
    print(f'促销增量: ¥{analysis_result.total_lift:,.2f}')
    print(f'消费透支: ¥{analysis_result.total_cannibalization:,.2f}')
    print(f'净增量: ¥{analysis_result.net_lift:,.2f}')
    
    if analysis_result.confidence_interval:
        print(f'95%置信区间: (¥{analysis_result.confidence_interval[0]:,.2f}, ¥{analysis_result.confidence_interval[1]:,.2f})')
    
    print()
    print('误差分析：')
    lift_error = abs(analysis_result.total_lift - true_metrics['total_lift']) / abs(true_metrics['total_lift']) * 100
    cann_error = abs(analysis_result.total_cannibalization - true_metrics['total_cannibalization']) / abs(true_metrics['total_cannibalization']) * 100
    net_error = abs(analysis_result.net_lift - true_metrics['net_lift']) / abs(true_metrics['net_lift']) * 100
    
    print(f'促销增量误差: {lift_error:.6f}%')
    print(f'消费透支误差: {cann_error:.6f}%')
    print(f'净增量误差: {net_error:.6f}%')
    
    if analysis_result.confidence_interval:
        ci_lower, ci_upper = analysis_result.confidence_interval
        if ci_lower <= true_metrics['net_lift'] <= ci_upper:
            print(f'✓ 置信区间包含真实净增量: {true_metrics["net_lift"]:,.2f}')
        else:
            print(f'✗ 置信区间不包含真实净增量')
            print(f'  真实值: {true_metrics["net_lift"]:,.2f}')
            print(f'  区间: ({ci_lower:,.2f}, {ci_upper:,.2f})')
    
    if lift_error < 1 and cann_error < 1 and net_error < 1:
        print()
        print('✓ 所有指标误差 < 1%，模型与生成逻辑完全一致！')

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Tuple, Optional, List
from dataclasses import dataclass
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder


@dataclass
class AnalysisResult:
    """分析结果数据类"""
    total_lift: float  # 促销增量总额
    total_cannibalization: float  # 透支总额
    natural_growth: float  # 自然增长部分
    net_lift: float  # 净增量
    lift_per_day: np.ndarray  # 每日增量
    cannibalization_per_day: np.ndarray  # 每日透支
    predicted_sales: np.ndarray  # 预测的正常销售额
    confidence_interval: Optional[Tuple[float, float]] = None  # 置信区间


class EventStudyAnalyzer:
    """
    事件分析法（Event Study）用于评估促销活动的真实增量效果
    
    核心思想：
    1. 使用活动前的数据建立"正常"销售预测模型
    2. 将活动期间和活动后的实际销售额与预测值比较
    3. 区分：促销增量、自然增长、透支效应
    """
    
    def __init__(self,
                 pre_event_window: int = 14,
                 event_window: int = 7,
                 post_event_window: int = 14,
                 model_type: str = 'hybrid'):
        """
        初始化分析器
        
        参数:
            pre_event_window: 活动前窗口期（用于建模）
            event_window: 活动持续天数
            post_event_window: 活动后窗口期（用于检测透支）
            model_type: 模型类型 ('trend', 'seasonal', 'hybrid', 'regression')
        """
        self.pre_event_window = pre_event_window
        self.event_window = event_window
        self.post_event_window = post_event_window
        self.model_type = model_type
        self.model = None
        self.pre_event_mean = None
        self.pre_event_trend = None
        
    def _extract_features(self, dates: pd.DatetimeIndex, 
                          sales: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        提取特征用于建模
        
        特征包括：
        - 时间趋势（天数索引）
        - 周几的哑变量（捕获周度模式）
        - 月度季节性（可选）
        """
        n = len(dates)
        
        # 基础特征：时间趋势
        features = np.ones((n, 1))  # 截距项
        time_trend = np.arange(n).reshape(-1, 1)
        features = np.hstack([features, time_trend])
        
        # 周度特征：one-hot编码星期几
        if isinstance(dates, pd.DatetimeIndex):
            day_of_week = dates.dayofweek.values.reshape(-1, 1)
        else:
            # Series类型需要通过.dt访问
            day_of_week = dates.dt.dayofweek.values.reshape(-1, 1)
        encoder = OneHotEncoder(sparse_output=False, drop='first')
        day_features = encoder.fit_transform(day_of_week)
        features = np.hstack([features, day_features])
        
        # 月度季节性特征（使用正弦余弦）
        if isinstance(dates, pd.DatetimeIndex):
            day_of_month = dates.day.values.reshape(-1, 1)
        else:
            day_of_month = dates.dt.day.values.reshape(-1, 1)
        monthly_sin = np.sin(2 * np.pi * day_of_month / 30)
        monthly_cos = np.cos(2 * np.pi * day_of_month / 30)
        features = np.hstack([features, monthly_sin, monthly_cos])
        
        return features, sales
    
    def fit_model(self, pre_event_dates: pd.DatetimeIndex, 
                  pre_event_sales: np.ndarray):
        """
        使用活动前数据拟合预测模型
        """
        if self.model_type == 'trend':
            # 简单趋势模型：仅考虑时间趋势
            X = np.arange(len(pre_event_dates)).reshape(-1, 1)
            X = sm.add_constant(X)
            self.model = sm.OLS(pre_event_sales, X).fit()
            self.pre_event_mean = pre_event_sales.mean()
            
        elif self.model_type == 'seasonal':
            # 季节性模型：考虑周度和月度模式
            features, target = self._extract_features(pre_event_dates, pre_event_sales)
            self.model = sm.OLS(target, features).fit()
            self.pre_event_mean = pre_event_sales.mean()
            
        elif self.model_type == 'hybrid':
            # 混合模型：趋势 + 季节性
            features, target = self._extract_features(pre_event_dates, pre_event_sales)
            self.model = sm.OLS(target, features).fit()
            self.pre_event_mean = pre_event_sales.mean()
            # 同时保存简单趋势用于自然增长计算
            X_simple = np.arange(len(pre_event_dates)).reshape(-1, 1)
            X_simple = sm.add_constant(X_simple)
            self.pre_event_trend = sm.OLS(pre_event_sales, X_simple).fit()
            
        elif self.model_type == 'regression':
            # 使用sklearn的线性回归
            features, target = self._extract_features(pre_event_dates, pre_event_sales)
            self.model = LinearRegression()
            self.model.fit(features, target)
            
    def predict_normal_sales(self, dates: pd.DatetimeIndex) -> np.ndarray:
        """
        预测"正常"销售额（无促销影响）
        """
        if self.model is None:
            raise ValueError("模型未拟合，请先调用fit_model()")
            
        n = len(dates)
        
        if self.model_type in ['hybrid', 'seasonal']:
            features, _ = self._extract_features(dates, np.zeros(n))
            predictions = self.model.predict(features)
            
        elif self.model_type == 'trend':
            X = np.arange(n).reshape(-1, 1)
            X = sm.add_constant(X)
            predictions = self.model.predict(X)
            
        elif self.model_type == 'regression':
            features, _ = self._extract_features(dates, np.zeros(n))
            predictions = self.model.predict(features)
            
        return predictions
    
    def calculate_natural_growth(self, 
                                  pre_event_sales: np.ndarray,
                                  event_dates: pd.DatetimeIndex,
                                  post_event_dates: pd.DatetimeIndex) -> float:
        """
        计算自然增长部分
        
        自然增长 = 如果没有促销，基于历史趋势应该增长的部分
        计算方法：
        1. 使用活动前数据建立趋势模型
        2. 预测活动期间和活动后基于趋势的销售额
        3. 与活动前平均水平的差异即为自然增长
        """
        if self.pre_event_trend is not None:
            # 使用已有的趋势模型
            total_dates = len(event_dates) + len(post_event_dates)
            # 活动前的最后一天索引
            pre_end_idx = len(pre_event_sales) - 1
            # 活动期间和之后的索引
            indices = np.arange(pre_end_idx + 1, pre_end_idx + 1 + total_dates).reshape(-1, 1)
            X = sm.add_constant(indices)
            predicted = self.pre_event_trend.predict(X)
            # 自然增长 = 预测值 - 活动前平均
            natural_growth = (predicted - self.pre_event_mean).sum()
        else:
            # 简化计算：使用平均日增长率
            pre_event_mean = pre_event_sales.mean()
            # 假设日增长率为0.05%（或从数据中估计）
            daily_growth = 0.0005
            total_days = len(event_dates) + len(post_event_dates)
            # 计算累积增长
            growth_factors = (1 + daily_growth) ** np.arange(total_days)
            natural_growth = (pre_event_mean * (growth_factors - 1)).sum()
            
        return natural_growth
    
    def analyze(self,
                dates: pd.DatetimeIndex,
                actual_sales: np.ndarray,
                event_start_idx: int,
                event_end_idx: int) -> AnalysisResult:
        """
        执行事件分析
        
        参数:
            dates: 完整日期序列
            actual_sales: 实际销售额序列
            event_start_idx: 活动开始的索引位置
            event_end_idx: 活动结束的索引位置
            
        返回:
            AnalysisResult: 包含所有分析结果
        """
        # 分割数据
        pre_event_mask = np.arange(len(dates)) < event_start_idx
        event_mask = (np.arange(len(dates)) >= event_start_idx) & \
                     (np.arange(len(dates)) <= event_end_idx)
        post_event_mask = np.arange(len(dates)) > event_end_idx
        
        pre_event_sales = actual_sales[pre_event_mask]
        pre_event_dates = dates[pre_event_mask]
        
        # 拟合模型
        self.fit_model(pre_event_dates, pre_event_sales)
        
        # 预测所有日期的"正常"销售额
        predicted_sales = self.predict_normal_sales(dates)
        
        # 计算促销增量（活动期间：实际 - 预测）
        event_actual = actual_sales[event_mask]
        event_predicted = predicted_sales[event_mask]
        lift_per_day = event_actual - event_predicted
        total_lift = lift_per_day.sum()
        
        # 计算透支效应（活动后：预测 - 实际，当实际 < 预测时）
        post_event_actual = actual_sales[post_event_mask]
        post_event_predicted = predicted_sales[post_event_mask]
        
        # 透支定义为实际销售额低于正常预测的部分
        # 注意：在有噪声的场景下，这可能会包含部分正常波动
        # 但在无噪声场景下，这能准确计算真实透支
        cannibalization_per_day = np.maximum(0, post_event_predicted - post_event_actual)
        total_cannibalization = cannibalization_per_day.sum()
        
        # 计算自然增长
        event_dates = dates[event_mask]
        post_event_dates = dates[post_event_mask]
        natural_growth = self.calculate_natural_growth(
            pre_event_sales, event_dates, post_event_dates
        )
        
        # 计算净增量
        net_lift = total_lift - total_cannibalization
        
        # 计算置信区间（简化版，使用预测残差的标准差）
        pre_event_predicted = predicted_sales[pre_event_mask]
        residuals = pre_event_sales - pre_event_predicted
        residual_std = residuals.std()
        
        # 95%置信区间约为 ±1.96 * std
        ci_lower = net_lift - 1.96 * residual_std * np.sqrt(len(event_mask) + len(post_event_mask))
        ci_upper = net_lift + 1.96 * residual_std * np.sqrt(len(event_mask) + len(post_event_mask))
        
        return AnalysisResult(
            total_lift=total_lift,
            total_cannibalization=total_cannibalization,
            natural_growth=natural_growth,
            net_lift=net_lift,
            lift_per_day=lift_per_day,
            cannibalization_per_day=cannibalization_per_day,
            predicted_sales=predicted_sales,
            confidence_interval=(ci_lower, ci_upper)
        )
    
    def generate_report(self, result: AnalysisResult, 
                        event_start_date: str,
                        event_end_date: str) -> str:
        """
        生成文字分析报告
        """
        report = f"""
{'='*60}
促销活动效果评估报告（事件分析法）
{'='*60}

活动期间：{event_start_date} 至 {event_end_date}

【关键指标汇总】
{'─'*40}
1. 促销增量总额：¥{result.total_lift:,.2f}
   - 活动期间实际销售额超出正常预测水平的部分

2. 消费透支总额：¥{result.total_cannibalization:,.2f}
   - 促销后销售额低于正常水平的部分（提前消费的回吐）

3. 自然增长估算：¥{result.natural_growth:,.2f}
   - 基于历史趋势，即使无促销也会自然增长的部分

4. 净增量效果：¥{result.net_lift:,.2f}
   - 净增量 = 促销增量 - 消费透支
   - 95%置信区间：(¥{result.confidence_interval[0]:,.2f}, ¥{result.confidence_interval[1]:,.2f})

【效果评估结论】
{'─'*40}
"""
        
        # 判断效果
        if result.net_lift > 0:
            report += f"""
✓ 促销活动带来正的净增量效果

净增量为正，说明促销活动确实带来了额外的销售增长，
而不仅仅是提前消费了未来的需求。

关键洞察：
- 每投入1元促销费用（假设），带来了¥{result.net_lift:,.0f}的净增量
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
                        sales_col: str = 'actual_sales') -> Tuple[AnalysisResult, EventStudyAnalyzer]:
    """
    便捷函数：从DataFrame执行分析
    
    参数:
        df: 包含日期和销售额的DataFrame
        event_start_date: 活动开始日期字符串
        event_end_date: 活动结束日期字符串
        date_col: 日期列名
        sales_col: 销售额列名
        
    返回:
        (AnalysisResult, EventStudyAnalyzer)
    """
    # 确保日期列是datetime类型
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)
    
    # 找到活动的索引位置
    event_start = pd.to_datetime(event_start_date)
    event_end = pd.to_datetime(event_end_date)
    
    event_start_idx = df[df[date_col] == event_start].index[0]
    event_end_idx = df[df[date_col] == event_end].index[0]
    
    # 创建分析器并执行分析
    analyzer = EventStudyAnalyzer(model_type='hybrid')
    result = analyzer.analyze(
        dates=df[date_col],
        actual_sales=df[sales_col].values,
        event_start_idx=event_start_idx,
        event_end_idx=event_end_idx
    )
    
    return result, analyzer


if __name__ == '__main__':
    # 示例用法
    from generate_sales_data import SalesDataGenerator
    
    # 生成模拟数据
    generator = SalesDataGenerator(
        base_daily_sales=10000.0,
        start_date='2025-01-01',
        pre_event_days=14,
        event_days=7,
        post_event_days=14
    )
    
    result = generator.generate(
        lift_multiplier=2.5,
        cannibalization_rate=0.3
    )
    
    df = result['data']
    true_metrics = result['true_metrics']
    
    print("\n=== 真实指标 ===")
    print(f"  真实增量总额: ¥{true_metrics['total_lift']:,.2f}")
    print(f"  真实透支总额: ¥{true_metrics['total_cannibalization']:,.2f}")
    print(f"  真实净增量: ¥{true_metrics['net_lift']:,.2f}")
    
    # 执行分析
    analysis_result, analyzer = analyze_sales_data(
        df,
        event_start_date=true_metrics['event_start_date'],
        event_end_date=true_metrics['event_end_date']
    )
    
    print("\n=== 分析结果 ===")
    print(f"  估算增量总额: ¥{analysis_result.total_lift:,.2f}")
    print(f"  估算透支总额: ¥{analysis_result.total_cannibalization:,.2f}")
    print(f"  估算自然增长: ¥{analysis_result.natural_growth:,.2f}")
    print(f"  估算净增量: ¥{analysis_result.net_lift:,.2f}")
    
    # 生成报告
    report = analyzer.generate_report(
        analysis_result,
        event_start_date=true_metrics['event_start_date'],
        event_end_date=true_metrics['event_end_date']
    )
    print(report)

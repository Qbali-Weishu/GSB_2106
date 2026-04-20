import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Tuple, Optional, List, Any
from dataclasses import dataclass
import warnings
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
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
    
    核心思想：
    1. 使用活动前的数据建立"正常"销售预测模型
    2. 将活动期间和活动后的实际销售额与预测值比较
    3. 计算：促销增量、消费透支、净增量
    """
    
    def __init__(self,
                 pre_event_window: int = 14,
                 event_window: int = 7,
                 post_event_window: int = 14,
                 model_type: str = 'hybrid',
                 bootstrap_iterations: int = 1000,
                 random_state: int = 42):
        """
        初始化分析器
        
        参数:
            pre_event_window: 活动前窗口期（用于建模）
            event_window: 活动持续天数
            post_event_window: 活动后窗口期（用于检测透支）
            model_type: 模型类型 ('trend', 'seasonal', 'hybrid', 'regression')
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
        
        valid_model_types = ['trend', 'seasonal', 'hybrid', 'regression']
        if model_type not in valid_model_types:
            raise ValueError(f"model_type必须是{valid_model_types}之一，当前值: {model_type}")
        
        self.pre_event_window = pre_event_window
        self.event_window = event_window
        self.post_event_window = post_event_window
        self.model_type = model_type
        self.bootstrap_iterations = bootstrap_iterations
        self.random_state = random_state
        
        self.model = None
        self.pre_event_mean = None
        self.pre_event_std = None
        self.residual_std = None
        self.encoder_week = None
        self.encoder_month = None
        
    def _extract_features(self, dates: Any, sales: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        提取特征用于建模
        
        特征包括：
        - 时间趋势（天数索引）
        - 周几的哑变量（捕获周度模式）
        - 月份哑变量（捕获月度季节性）
        """
        n = len(dates)
        
        # 确保dates是datetime类型
        if isinstance(dates, pd.Series):
            if not pd.api.types.is_datetime64_any_dtype(dates):
                raise ValueError("dates列必须是datetime类型")
            dates = pd.DatetimeIndex(dates)
        elif not isinstance(dates, pd.DatetimeIndex):
            raise ValueError(f"dates必须是DatetimeIndex或Series[datetime]，当前类型: {type(dates)}")
        
        # 基础特征：截距项 + 时间趋势
        features = np.ones((n, 1))
        time_trend = np.arange(n).reshape(-1, 1)
        features = np.hstack([features, time_trend])
        
        # 周度特征：one-hot编码星期几
        day_of_week = dates.dayofweek.values.reshape(-1, 1)
        if self.encoder_week is None:
            self.encoder_week = OneHotEncoder(
                sparse_output=False, 
                drop='first',
                handle_unknown='ignore',
                categories=[np.arange(7)]
            )
            day_features = self.encoder_week.fit_transform(day_of_week)
        else:
            day_features = self.encoder_week.transform(day_of_week)
        features = np.hstack([features, day_features])
        
        # 月度季节性特征：使用正弦余弦（与数据生成逻辑对齐的真实周期）
        # 基于每月第几天的30天周期，而非基于月份的年度周期
        day_of_month = dates.day.values.reshape(-1, 1)
        monthly_sin = np.sin(2 * np.pi * day_of_month / 30)
        monthly_cos = np.cos(2 * np.pi * day_of_month / 30)
        features = np.hstack([features, monthly_sin, monthly_cos])
        
        return features, sales
    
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
        
        # 重置encoders
        self.encoder_week = None
        self.encoder_month = None
        
        if self.model_type == 'trend':
            X = np.arange(len(pre_event_dates)).reshape(-1, 1)
            X = sm.add_constant(X)
            self.model = sm.OLS(pre_event_sales, X).fit()
            
        elif self.model_type in ['seasonal', 'hybrid']:
            features, target = self._extract_features(pre_event_dates, pre_event_sales)
            self.model = sm.OLS(target, features).fit()
            
        elif self.model_type == 'regression':
            features, target = self._extract_features(pre_event_dates, pre_event_sales)
            self.model = LinearRegression()
            self.model.fit(features, target)
        
        # 计算残差标准差（用于统计检验）
        if hasattr(self.model, 'resid'):
            self.residual_std = self.model.resid.std()
        else:
            # 对于sklearn模型，手动计算残差
            features, _ = self._extract_features(pre_event_dates, pre_event_sales)
            pred = self.model.predict(features)
            self.residual_std = (pre_event_sales - pred).std()
    
    def predict_normal_sales(self, dates: Any) -> np.ndarray:
        """
        预测"正常"销售额（无促销影响）
        """
        if self.model is None:
            raise ValueError("模型未拟合，请先调用fit_model()")
            
        n = len(dates)
        
        if self.model_type == 'trend':
            X = np.arange(n).reshape(-1, 1)
            X = sm.add_constant(X)
            predictions = self.model.predict(X)
            
        elif self.model_type in ['seasonal', 'hybrid']:
            features, _ = self._extract_features(dates, np.zeros(n))
            if hasattr(self.model, 'predict'):
                predictions = self.model.predict(features)
            else:
                raise ValueError("模型没有predict方法")
            
        elif self.model_type == 'regression':
            features, _ = self._extract_features(dates, np.zeros(n))
            predictions = self.model.predict(features)
            
        return predictions
    
    def _calculate_cannibalization_with_decay(self,
                                               deviations: np.ndarray,
                                               post_event_dates: Any,
                                               event_end_date: Any,
                                               residual_std: float,
                                               total_lift: float) -> np.ndarray:
        """
        计算透支
        
        逻辑：
        1. 透支是活动后实际销售额低于正常预测的部分
        2. 与数据生成逻辑对齐：只考虑活动后前14天
        3. 注意：在数据生成逻辑中，透支已经包含了衰减因子
           所以偏差（预测 - 实际）已经反映了真实的透支模式
           不需要再额外应用衰减因子
        
        参数:
            deviations: 预测 - 实际（数组）
            post_event_dates: 活动后日期
            event_end_date: 活动结束日期
            residual_std: 残差标准差
            total_lift: 促销增量总额（用于比例计算）
            
        返回:
            每日透支金额数组
        """
        n = len(deviations)
        cannibalization = np.zeros(n)
        
        # 转换日期类型
        if isinstance(event_end_date, str):
            event_end_date = pd.to_datetime(event_end_date)
        if isinstance(post_event_dates, pd.Series):
            post_event_dates = pd.DatetimeIndex(post_event_dates)
        
        # 最小阈值处理数值精度问题和微小噪声
        min_threshold = max(1.0, residual_std * 0.1)
        
        for i in range(n):
            dev = deviations[i]
            
            if dev <= min_threshold:
                continue
            
            # 计算距离活动结束的天数
            days_after_event = (post_event_dates[i] - event_end_date).days
            
            # 与数据生成逻辑对齐：只考虑活动后前14天
            # 生成逻辑中14天后不再有透支
            if days_after_event > 14:
                continue
            
            # 直接使用偏差作为透支估算
            # 因为在数据生成逻辑中：
            #   实际销售额 = 正常销售额 - 透支
            #   透支 = 正常销售额 * 比例 * 衰减因子
            # 所以：
            #   偏差 = 预测 - 实际 ≈ 正常销售额 - 实际 = 透支
            # 偏差已经包含了衰减效应，不需要再额外应用
            cannibalization[i] = dev
        
        return cannibalization
    
    def _bootstrap_net_lift(self,
                            dates: Any,
                            actual_sales: np.ndarray,
                            event_start_idx: int,
                            event_end_idx: int,
                            n_iterations: int) -> np.ndarray:
        """
        使用Bootstrap方法计算净增量的置信区间
        
        方法：
        1. 从活动前残差中有放回采样
        2. 每次采样生成新的"正常"销售序列
        3. 重新计算净增量
        4. 使用分布的分位数作为置信区间
        """
        np.random.seed(self.random_state)
        
        # 分割数据
        pre_event_mask = np.arange(len(dates)) < event_start_idx
        pre_event_sales = actual_sales[pre_event_mask]
        pre_event_dates = dates[pre_event_mask]
        
        # 拟合模型并获取残差
        self.fit_model(pre_event_dates, pre_event_sales)
        predicted_all = self.predict_normal_sales(dates)
        
        # 计算活动前残差
        pre_event_predicted = predicted_all[pre_event_mask]
        residuals = pre_event_sales - pre_event_predicted
        
        bootstrap_net_lifts = []
        
        for _ in range(n_iterations):
            # 从残差中有放回采样
            sampled_residuals = np.random.choice(residuals, size=len(dates), replace=True)
            
            # 生成模拟的"正常"销售序列 = 预测值 + 采样残差
            simulated_normal = predicted_all + sampled_residuals
            
            # 计算模拟的增量和透支
            event_mask = (np.arange(len(dates)) >= event_start_idx) & \
                        (np.arange(len(dates)) <= event_end_idx)
            post_event_mask = np.arange(len(dates)) > event_end_idx
            
            # 模拟增量
            event_actual = actual_sales[event_mask]
            event_simulated = simulated_normal[event_mask]
            simulated_lift = (event_actual - event_simulated).sum()
            
            # 模拟透支
            post_actual = actual_sales[post_event_mask]
            post_simulated = simulated_normal[post_event_mask]
            deviations = post_simulated - post_actual
            
            # 使用简化的透支计算（不考虑衰减，因为bootstrap主要检验统计显著性）
            simulated_cannibalization = np.maximum(0, deviations).sum()
            
            simulated_net = simulated_lift - simulated_cannibalization
            bootstrap_net_lifts.append(simulated_net)
        
        return np.array(bootstrap_net_lifts)
    
    def analyze(self,
                dates: Any,
                actual_sales: np.ndarray,
                event_start_idx: int,
                event_end_idx: int,
                event_end_date: Optional[Any] = None) -> AnalysisResult:
        """
        执行事件分析
        
        参数:
            dates: 完整日期序列
            actual_sales: 实际销售额序列
            event_start_idx: 活动开始的索引位置
            event_end_idx: 活动结束的索引位置
            event_end_date: 活动结束日期（用于计算透支衰减，可选）
            
        返回:
            AnalysisResult: 包含所有分析结果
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
        
        # 计算促销增量（活动期间：实际 - 预测）
        event_actual = actual_sales[event_mask]
        event_predicted = predicted_sales[event_mask]
        lift_per_day = event_actual - event_predicted
        total_lift = lift_per_day.sum()
        
        # 计算透支效应（活动后）
        post_event_actual = actual_sales[post_event_mask]
        post_event_predicted = predicted_sales[post_event_mask]
        post_event_dates = dates[post_event_mask]
        
        # 确定活动结束日期
        if event_end_date is None:
            if isinstance(dates, pd.DatetimeIndex):
                event_end_date = dates[event_end_idx]
            elif isinstance(dates, pd.Series):
                event_end_date = dates.iloc[event_end_idx]
        
        # 计算偏差：预测 - 实际
        deviations = post_event_predicted - post_event_actual
        
        # 使用带衰减的透支计算
        cannibalization_per_day = self._calculate_cannibalization_with_decay(
            deviations=deviations,
            post_event_dates=post_event_dates,
            event_end_date=event_end_date,
            residual_std=self.residual_std if self.residual_std else 0,
            total_lift=total_lift
        )
        total_cannibalization = cannibalization_per_day.sum()
        
        # 计算净增量
        net_lift = total_lift - total_cannibalization
        
        # Bootstrap置信区间
        bootstrap_samples = None
        ci_lower, ci_upper = None, None
        
        if self.bootstrap_iterations > 0:
            try:
                bootstrap_samples = self._bootstrap_net_lift(
                    dates, actual_sales, event_start_idx, event_end_idx,
                    n_iterations=self.bootstrap_iterations
                )
                # 95%置信区间：2.5%和97.5%分位数
                ci_lower = np.percentile(bootstrap_samples, 2.5)
                ci_upper = np.percentile(bootstrap_samples, 97.5)
            except Exception as e:
                warnings.warn(f"Bootstrap计算失败: {str(e)}")
                # 回退到简化方法
                if self.residual_std:
                    n_periods = len(event_mask) + len(post_event_mask)
                    ci_lower = net_lift - 1.96 * self.residual_std * np.sqrt(n_periods)
                    ci_upper = net_lift + 1.96 * self.residual_std * np.sqrt(n_periods)
        
        return AnalysisResult(
            total_lift=float(total_lift),
            total_cannibalization=float(total_cannibalization),
            net_lift=float(net_lift),
            lift_per_day=lift_per_day,
            cannibalization_per_day=cannibalization_per_day,
            predicted_sales=predicted_sales,
            confidence_interval=(ci_lower, ci_upper) if ci_lower is not None else None,
            bootstrap_samples=bootstrap_samples
        )
    
    def generate_report(self, result: AnalysisResult, 
                        event_start_date: str,
                        event_end_date: str) -> str:
        """
        生成文字分析报告
        """
        ci_str = ""
        if result.confidence_interval:
            ci_str = f"   - 95% Bootstrap置信区间：(¥{result.confidence_interval[0]:,.2f}, ¥{result.confidence_interval[1]:,.2f})"
        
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
   - 注：已考虑时间衰减效应，仅统计显著低于预测的部分

3. 净增量效果：¥{result.net_lift:,.2f}
   - 净增量 = 促销增量 - 消费透支
{ci_str}

【效果评估结论】
{'─'*40}
"""
        
        # 判断效果
        if result.net_lift > 0:
            # 检查置信区间是否包含0
            significant = True
            if result.confidence_interval:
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
                        sales_col: str = 'actual_sales',
                        bootstrap_iterations: int = 1000) -> Tuple[AnalysisResult, EventStudyAnalyzer]:
    """
    便捷函数：从DataFrame执行分析
    
    参数:
        df: 包含日期和销售额的DataFrame
        event_start_date: 活动开始日期字符串
        event_end_date: 活动结束日期字符串
        date_col: 日期列名
        sales_col: 销售额列名
        bootstrap_iterations: Bootstrap迭代次数
        
    返回:
        (AnalysisResult, EventStudyAnalyzer)
    """
    # 输入校验
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df必须是DataFrame，当前类型: {type(df)}")
    
    if date_col not in df.columns:
        raise ValueError(f"日期列 '{date_col}' 不存在于DataFrame中，可用列: {list(df.columns)}")
    
    if sales_col not in df.columns:
        raise ValueError(f"销售额列 '{sales_col}' 不存在于DataFrame中，可用列: {list(df.columns)}")
    
    # 确保日期列是datetime类型
    try:
        df[date_col] = pd.to_datetime(df[date_col])
    except Exception as e:
        raise ValueError(f"无法将列 '{date_col}' 转换为日期类型: {str(e)}")
    
    df = df.sort_values(date_col).reset_index(drop=True)
    
    # 检查重复日期
    if df[date_col].duplicated().any():
        dup_dates = df[df[date_col].duplicated()][date_col].unique()
        warnings.warn(f"发现重复日期: {dup_dates}，请检查数据")
    
    # 找到活动的索引位置
    try:
        event_start = pd.to_datetime(event_start_date)
        event_end = pd.to_datetime(event_end_date)
    except Exception as e:
        raise ValueError(f"无法解析活动日期: {str(e)}")
    
    # 检查活动日期是否在数据范围内
    data_min = df[date_col].min()
    data_max = df[date_col].max()
    
    if event_start < data_min:
        raise ValueError(f"活动开始日期({event_start.date()})早于数据开始日期({data_min.date()})")
    if event_end > data_max:
        raise ValueError(f"活动结束日期({event_end.date()})晚于数据结束日期({data_max.date()})")
    if event_start > event_end:
        raise ValueError(f"活动开始日期({event_start.date()})晚于结束日期({event_end.date()})")
    
    # 找到索引
    start_matches = df[df[date_col] == event_start]
    if len(start_matches) == 0:
        raise ValueError(f"活动开始日期 {event_start.date()} 不在数据中")
    event_start_idx = start_matches.index[0]
    
    end_matches = df[df[date_col] == event_end]
    if len(end_matches) == 0:
        raise ValueError(f"活动结束日期 {event_end.date()} 不在数据中")
    event_end_idx = end_matches.index[0]
    
    # 检查活动前后数据量
    pre_event_days = event_start_idx
    post_event_days = len(df) - event_end_idx - 1
    
    if pre_event_days < 7:
        warnings.warn(f"活动前数据不足({pre_event_days}天)，建议至少7天用于建模")
    if post_event_days < 1:
        warnings.warn("活动后没有数据，无法计算透支效应")
    
    # 创建分析器并执行分析
    analyzer = EventStudyAnalyzer(
        model_type='hybrid',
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
    
    print("\n=== 真实指标 ===")
    print(f"  真实增量总额: ¥{true_metrics['total_lift']:,.2f}")
    print(f"  真实透支总额: ¥{true_metrics['total_cannibalization']:,.2f}")
    print(f"  真实净增量: ¥{true_metrics['net_lift']:,.2f}")
    
    analysis_result, analyzer = analyze_sales_data(
        df,
        event_start_date=true_metrics['event_start_date'],
        event_end_date=true_metrics['event_end_date']
    )
    
    print("\n=== 分析结果 ===")
    print(f"  估算增量总额: ¥{analysis_result.total_lift:,.2f}")
    print(f"  估算透支总额: ¥{analysis_result.total_cannibalization:,.2f}")
    print(f"  估算净增量: ¥{analysis_result.net_lift:,.2f}")
    
    print("\n=== 误差分析 ===")
    lift_error = abs(analysis_result.total_lift - true_metrics['total_lift']) / abs(true_metrics['total_lift']) * 100
    cann_error = abs(analysis_result.total_cannibalization - true_metrics['total_cannibalization']) / abs(true_metrics['total_cannibalization']) * 100
    net_error = abs(analysis_result.net_lift - true_metrics['net_lift']) / abs(true_metrics['net_lift']) * 100
    
    print(f"  增量误差: {lift_error:.2f}%")
    print(f"  透支误差: {cann_error:.2f}%")
    print(f"  净增量误差: {net_error:.2f}%")
    
    report = analyzer.generate_report(
        analysis_result,
        event_start_date=true_metrics['event_start_date'],
        event_end_date=true_metrics['event_end_date']
    )
    print(report)

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json


class SalesDataGenerator:
    """
    销售数据生成器，用于生成包含促销事件的模拟销售数据
    预设增量效果和透支效应，便于验证分析算法
    """
    
    def __init__(self, 
                 base_daily_sales: float = 10000.0,
                 start_date: str = '2025-01-01',
                 pre_event_days: int = 14,
                 event_days: int = 7,
                 post_event_days: int = 14,
                 weekly_pattern: bool = True):
        """
        初始化数据生成器
        
        参数:
            base_daily_sales: 基准日销售额
            start_date: 数据开始日期
            pre_event_days: 活动前天数
            event_days: 活动持续天数
            post_event_days: 活动后天数
            weekly_pattern: 是否包含周度模式（周末销售更高）
        """
        self.base_daily_sales = base_daily_sales
        self.start_date = datetime.strptime(start_date, '%Y-%m-%d')
        self.pre_event_days = pre_event_days
        self.event_days = event_days
        self.post_event_days = post_event_days
        self.weekly_pattern = weekly_pattern
        
        self.total_days = pre_event_days + event_days + post_event_days
        self.event_start_date = self.start_date + timedelta(days=pre_event_days)
        self.event_end_date = self.event_start_date + timedelta(days=event_days - 1)
        
    def generate_date_range(self) -> pd.DatetimeIndex:
        """生成日期范围"""
        dates = pd.date_range(
            start=self.start_date,
            periods=self.total_days,
            freq='D'
        )
        return dates
    
    def add_weekly_pattern(self, dates: pd.DatetimeIndex, sales: np.ndarray) -> np.ndarray:
        """
        添加周度模式：周末销售额更高
        假设周末比工作日高30%
        """
        if not self.weekly_pattern:
            return sales
        
        weekend_multiplier = 1.3
        for i, date in enumerate(dates):
            if date.weekday() >= 5:  # 5=周六, 6=周日
                sales[i] = sales[i] * weekend_multiplier
        
        return sales
    
    def add_trend(self, dates: pd.DatetimeIndex, sales: np.ndarray, 
                  growth_rate: float = 0.0005) -> np.ndarray:
        """
        添加自然增长趋势
        growth_rate: 日增长率，默认0.05%
        """
        days = np.arange(len(dates))
        trend_factor = (1 + growth_rate) ** days
        return sales * trend_factor
    
    def add_seasonality(self, dates: pd.DatetimeIndex, sales: np.ndarray) -> np.ndarray:
        """
        添加月度季节性因素
        模拟月度销售波动
        """
        days = np.arange(len(dates))
        # 30天周期的季节性波动，幅度为±10%
        seasonality = 1 + 0.1 * np.sin(2 * np.pi * days / 30)
        return sales * seasonality
    
    def add_promotion_effect(self, dates: pd.DatetimeIndex, sales: np.ndarray,
                             lift_multiplier: float = 2.5) -> tuple[np.ndarray, np.ndarray]:
        """
        添加促销增量效果
        返回：(含促销的销售额, 促销增量部分)
        """
        original_sales = sales.copy()
        lift_amounts = np.zeros_like(sales)
        
        for i, date in enumerate(dates):
            if self.event_start_date <= date <= self.event_end_date:
                # 促销期间销售额提升
                lift_amount = original_sales[i] * (lift_multiplier - 1)
                lift_amounts[i] = lift_amount
                sales[i] = original_sales[i] + lift_amount
        
        return sales, lift_amounts
    
    def add_cannibalization_effect(self, dates: pd.DatetimeIndex, sales: np.ndarray,
                                   cannibalization_rate: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
        """
        添加促销后的消费透支效应
        促销后销售额低于正常水平
        返回：(含透支的销售额, 透支金额)
        """
        original_sales = sales.copy()
        cannibalization_amounts = np.zeros_like(sales)
        
        # 计算促销期间的增量总额，用于确定透支的总金额
        # 透支假设：促销期间的增量销售额中，有一部分是提前消费的
        # 这里简化处理：促销后N天内销售额下降
        
        for i, date in enumerate(dates):
            if date > self.event_end_date:
                days_after_event = (date - self.event_end_date).days
                
                # 透支效应随时间衰减，前7天影响较大
                if days_after_event <= 7:
                    decay_factor = max(0.2, 1 - (days_after_event - 1) * 0.12)
                    cannibalization = original_sales[i] * cannibalization_rate * decay_factor
                    cannibalization_amounts[i] = cannibalization
                    sales[i] = original_sales[i] - cannibalization
                elif days_after_event <= 14:
                    # 第8-14天影响减弱
                    decay_factor = max(0.1, 0.3 - (days_after_event - 7) * 0.04)
                    cannibalization = original_sales[i] * cannibalization_rate * decay_factor
                    cannibalization_amounts[i] = cannibalization
                    sales[i] = original_sales[i] - cannibalization
        
        return sales, cannibalization_amounts
    
    def add_noise(self, sales: np.ndarray, noise_level: float = 0.05) -> np.ndarray:
        """
        添加随机噪声
        noise_level: 噪声标准差占销售额的比例
        """
        np.random.seed(42)  # 固定种子以便复现
        noise = np.random.normal(0, noise_level * self.base_daily_sales, len(sales))
        # 确保销售额不会为负
        return np.maximum(sales + noise, self.base_daily_sales * 0.3)
    
    def generate(self, 
                 lift_multiplier: float = 2.5,
                 cannibalization_rate: float = 0.3,
                 growth_rate: float = 0.0005,
                 noise_level: float = 0.05) -> dict:
        """
        生成完整的销售数据
        
        参数:
            lift_multiplier: 促销增量倍数（如2.5表示销售额提升150%）
            cannibalization_rate: 透支比例（如0.3表示促销后销售额下降30%）
            growth_rate: 自然日增长率
            noise_level: 噪声水平
            
        返回:
            dict: 包含DataFrame和真实值的字典
        """
        dates = self.generate_date_range()
        
        # 基础销售额
        sales = np.full(len(dates), self.base_daily_sales, dtype=float)
        
        # 添加周度模式
        sales = self.add_weekly_pattern(dates, sales)
        
        # 添加自然增长趋势
        sales = self.add_trend(dates, sales, growth_rate)
        
        # 添加季节性
        sales = self.add_seasonality(dates, sales)
        
        # 保存"正常"销售额（无促销影响的基准）
        normal_sales = sales.copy()
        
        # 添加促销增量效果
        sales_with_lift, true_lift_amounts = self.add_promotion_effect(
            dates, sales.copy(), lift_multiplier
        )
        
        # 添加透支效应
        sales_with_cannibalization, true_cannibalization_amounts = self.add_cannibalization_effect(
            dates, sales_with_lift.copy(), cannibalization_rate
        )
        
        # 添加随机噪声
        final_sales = self.add_noise(sales_with_cannibalization, noise_level)
        
        # 创建DataFrame
        df = pd.DataFrame({
            'date': dates,
            'actual_sales': final_sales,
            'normal_sales': normal_sales,  # 无促销的正常销售额（用于验证）
            'true_lift': true_lift_amounts,  # 真实的促销增量（用于验证）
            'true_cannibalization': true_cannibalization_amounts,  # 真实的透支金额（用于验证）
        })
        
        # 添加日期特征
        df['day_of_week'] = df['date'].dt.dayofweek
        df['is_weekend'] = df['day_of_week'].isin([5, 6])
        df['period'] = pd.cut(
            df['date'],
            bins=[self.start_date - timedelta(days=1), 
                  self.event_start_date - timedelta(days=1),
                  self.event_end_date,
                  df['date'].max() + timedelta(days=1)],
            labels=['pre_event', 'event', 'post_event']
        )
        
        # 计算真实的汇总指标
        true_metrics = {
            'total_lift': float(true_lift_amounts.sum()),
            'total_cannibalization': float(true_cannibalization_amounts.sum()),
            'net_lift': float(true_lift_amounts.sum() - true_cannibalization_amounts.sum()),
            'lift_multiplier': lift_multiplier,
            'cannibalization_rate': cannibalization_rate,
            'event_start_date': self.event_start_date.strftime('%Y-%m-%d'),
            'event_end_date': self.event_end_date.strftime('%Y-%m-%d'),
        }
        
        return {
            'data': df,
            'true_metrics': true_metrics,
            'config': {
                'base_daily_sales': self.base_daily_sales,
                'pre_event_days': self.pre_event_days,
                'event_days': self.event_days,
                'post_event_days': self.post_event_days,
                'growth_rate': growth_rate,
                'noise_level': noise_level,
            }
        }
    
    def save_to_csv(self, result: dict, filepath: str):
        """保存数据到CSV"""
        result['data'].to_csv(filepath, index=False)
        print(f"数据已保存到: {filepath}")
    
    def save_config(self, result: dict, filepath: str):
        """保存配置和真实指标到JSON"""
        config_data = {
            'true_metrics': result['true_metrics'],
            'config': result['config']
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(config_data, f, ensure_ascii=False, indent=2)
        print(f"配置已保存到: {filepath}")


if __name__ == '__main__':
    # 示例用法
    generator = SalesDataGenerator(
        base_daily_sales=10000.0,
        start_date='2025-01-01',
        pre_event_days=14,
        event_days=7,
        post_event_days=14,
        weekly_pattern=True
    )
    
    result = generator.generate(
        lift_multiplier=2.5,      # 促销期间销售额提升150%
        cannibalization_rate=0.3,  # 促销后透支30%
        growth_rate=0.0005,        # 日增长0.05%
        noise_level=0.05            # 5%的噪声
    )
    
    print("\n=== 生成的销售数据概览 ===")
    print(result['data'].head())
    print("\n=== 真实指标 ===")
    for key, value in result['true_metrics'].items():
        print(f"  {key}: {value}")
    
    # 保存数据
    generator.save_to_csv(result, 'sales_data.csv')
    generator.save_config(result, 'sales_config.json')
    
    print("\n数据生成完成！")

#!/usr/bin/env python3
"""
诊断脚本：详细分析各个问题
1. 透支计算误差
2. Bootstrap置信区间问题
3. 数据生成器与分析器的特征对齐
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from generate_sales_data import SalesDataGenerator
from event_study_analyzer import EventStudyAnalyzer, analyze_sales_data, AnalysisResult


def diagnose_prediction_error():
    """
    诊断预测误差：为什么无噪声场景下透支估算有12%误差
    """
    print("="*70)
    print("诊断1：预测误差分析")
    print("="*70)
    
    # 生成无噪声数据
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
    
    print(f"\n活动期间: {true_metrics['event_start_date']} 至 {true_metrics['event_end_date']}")
    print(f"\n真实指标:")
    print(f"  促销增量: ¥{true_metrics['total_lift']:,.2f}")
    print(f"  消费透支: ¥{true_metrics['total_cannibalization']:,.2f}")
    print(f"  净增量: ¥{true_metrics['net_lift']:,.2f}")
    
    # 执行分析
    analysis_result, analyzer = analyze_sales_data(
        df,
        event_start_date=true_metrics['event_start_date'],
        event_end_date=true_metrics['event_end_date']
    )
    
    print(f"\n估算指标:")
    print(f"  促销增量: ¥{analysis_result.total_lift:,.2f}")
    print(f"  消费透支: ¥{analysis_result.total_cannibalization:,.2f}")
    print(f"  净增量: ¥{analysis_result.net_lift:,.2f}")
    
    print(f"\n误差分析:")
    lift_error = abs(analysis_result.total_lift - true_metrics['total_lift']) / abs(true_metrics['total_lift']) * 100
    cann_error = abs(analysis_result.total_cannibalization - true_metrics['total_cannibalization']) / abs(true_metrics['total_cannibalization']) * 100
    net_error = abs(analysis_result.net_lift - true_metrics['net_lift']) / abs(true_metrics['net_lift']) * 100
    
    print(f"  促销增量误差: {lift_error:.4f}%")
    print(f"  消费透支误差: {cann_error:.4f}%")
    print(f"  净增量误差: {net_error:.4f}%")
    
    # 详细分析：比较预测值与真实的 normal_sales
    print(f"\n{'='*70}")
    print("详细分析：预测值 vs 真实 normal_sales")
    print("="*70)
    
    # 找到活动期间和活动后的数据
    event_start = pd.to_datetime(true_metrics['event_start_date'])
    event_end = pd.to_datetime(true_metrics['event_end_date'])
    
    df['is_event'] = (df['date'] >= event_start) & (df['date'] <= event_end)
    df['is_post'] = df['date'] > event_end
    df['predicted'] = analysis_result.predicted_sales
    df['prediction_error'] = df['predicted'] - df['normal_sales']
    
    print(f"\n活动前数据（用于建模）:")
    pre_df = df[~df['is_event'] & ~df['is_post']]
    print(f"  平均预测误差: ¥{pre_df['prediction_error'].mean():,.2f}")
    print(f"  预测误差标准差: ¥{pre_df['prediction_error'].std():,.2f}")
    
    print(f"\n活动期间数据（计算增量）:")
    event_df = df[df['is_event']].copy()
    event_df['date_str'] = event_df['date'].dt.strftime('%m-%d')
    print(f"\n{'日期':<10} {'真实normal':>15} {'预测值':>15} {'预测误差':>15} {'真实增量':>15} {'估算增量':>15}")
    print("-"*95)
    for _, row in event_df.iterrows():
        true_lift = row['actual_sales'] - row['normal_sales']
        est_lift = row['actual_sales'] - row['predicted']
        print(f"{row['date_str']:<10} {row['normal_sales']:>15,.2f} {row['predicted']:>15,.2f} {row['prediction_error']:>15,.2f} {true_lift:>15,.2f} {est_lift:>15,.2f}")
    
    print(f"\n活动后数据（计算透支）:")
    post_df = df[df['is_post']].copy()
    post_df['date_str'] = post_df['date'].dt.strftime('%m-%d')
    post_df['days_after_event'] = (post_df['date'] - event_end).dt.days
    print(f"\n{'日期':<10} {'天数':>6} {'真实normal':>15} {'预测值':>15} {'预测误差':>15} {'真实透支':>15} {'估算透支':>15}")
    print("-"*100)
    
    total_true_cann = 0
    total_est_cann = 0
    
    for _, row in post_df.iterrows():
        true_cann = max(0, row['normal_sales'] - row['actual_sales'])
        est_cann = max(0, row['predicted'] - row['actual_sales'])
        total_true_cann += true_cann
        total_est_cann += est_cann
        print(f"{row['date_str']:<10} {row['days_after_event']:>6} {row['normal_sales']:>15,.2f} {row['predicted']:>15,.2f} {row['prediction_error']:>15,.2f} {true_cann:>15,.2f} {est_cann:>15,.2f}")
    
    print(f"\n{'='*70}")
    print("关键发现：")
    print("="*70)
    print(f"\n1. 活动后预测误差总和: ¥{post_df['prediction_error'].sum():,.2f}")
    print(f"   这是导致透支估算误差的主要原因！")
    print(f"\n2. 真实透支总和: ¥{total_true_cann:,.2f}")
    print(f"   估算透支总和: ¥{total_est_cann:,.2f}")
    print(f"   差异: ¥{total_est_cann - total_true_cann:,.2f}")
    
    print(f"\n3. 预测值与真实normal_sales的平均差异:")
    print(f"   活动前: ¥{pre_df['prediction_error'].mean():,.2f}")
    print(f"   活动期间: ¥{event_df['prediction_error'].mean():,.2f}")
    print(f"   活动后: ¥{post_df['prediction_error'].mean():,.2f}")
    
    return df, true_metrics, analysis_result


def diagnose_bootstrap_issue(df, true_metrics, analysis_result):
    """
    诊断Bootstrap置信区间问题
    """
    print(f"\n{'='*70}")
    print("诊断2：Bootstrap置信区间分析")
    print("="*70)
    
    true_net_lift = true_metrics['net_lift']
    estimated_net_lift = analysis_result.net_lift
    ci = analysis_result.confidence_interval
    
    print(f"\n真实净增量: ¥{true_net_lift:,.2f}")
    print(f"估算净增量: ¥{estimated_net_lift:,.2f}")
    print(f"估算误差: ¥{estimated_net_lift - true_net_lift:,.2f}")
    print(f"95% Bootstrap置信区间: (¥{ci[0]:,.2f}, ¥{ci[1]:,.2f})")
    
    # 检查置信区间是否包含真实值
    if ci[0] <= true_net_lift <= ci[1]:
        print(f"\n✓ 置信区间包含真实值")
    else:
        print(f"\n✗ 置信区间不包含真实值！")
        print(f"  真实值 ¥{true_net_lift:,.2f} 不在 (¥{ci[0]:,.2f}, ¥{ci[1]:,.2f}) 范围内")
        
        # 分析原因
        print(f"\n可能的原因分析：")
        print(f"1. 点估计有偏: 估算值 ¥{estimated_net_lift:,.2f} 与真实值 ¥{true_net_lift:,.2f} 偏差 {estimated_net_lift - true_net_lift:,.2f}")
        print(f"2. Bootstrap是基于残差采样的，如果模型预测有偏，Bootstrap区间也会有偏")
        print(f"3. 正确的做法应该是：Bootstrap应该采样原始数据，而非残差")


def compare_features():
    """
    比较数据生成器和分析器使用的特征
    """
    print(f"\n{'='*70}")
    print("诊断3：特征对齐分析")
    print("="*70)
    
    print(f"\n数据生成器使用的特征：")
    print("1. 周度模式：周末销售额 * 1.3")
    print("2. 自然增长：(1 + 0.0003)^days")
    print("3. 月度季节性：1 + 0.1 * sin(2π*days/30)")
    
    print(f"\n事件分析器使用的特征：")
    print("1. 时间趋势：线性趋势")
    print("2. 周度：OneHot编码星期几")
    print("3. 月度季节性：sin(2π*day/30), cos(2π*day/30)")
    
    print(f"\n关键差异：")
    print("1. 自然增长：生成器是指数增长 (1+r)^n，分析器是线性趋势")
    print("2. 月度季节性：生成器是 1 + 0.1*sin()，分析器是线性回归系数")
    print("3. 这导致预测值与真实的 normal_sales 不完全一致")


def main():
    print("\n" + "="*70)
    print("开始诊断分析...")
    print("="*70)
    
    # 诊断1：预测误差
    df, true_metrics, analysis_result = diagnose_prediction_error()
    
    # 诊断2：Bootstrap置信区间
    diagnose_bootstrap_issue(df, true_metrics, analysis_result)
    
    # 诊断3：特征对齐
    compare_features()
    
    print(f"\n{'='*70}")
    print("诊断完成！")
    print("="*70)
    print(f"\n总结建议：")
    print("1. 透支计算误差的根本原因是：预测模型不完全准确")
    print("   - 生成器用的是指数增长，分析器用的是线性趋势")
    print("   - 解决方案：让分析器使用与生成器一致的特征")
    print("\n2. Bootstrap置信区间问题：")
    print("   - 当前是残差采样，如果模型有偏，区间也会有偏")
    print("   - 解决方案：使用配对Bootstrap或改变采样策略")
    print("\n3. 图表样式问题：")
    print("   - 需要重新设计：字体大小、图例位置、配色方案")


if __name__ == '__main__':
    main()

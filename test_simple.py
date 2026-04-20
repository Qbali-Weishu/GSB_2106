#!/usr/bin/env python3
"""简单测试脚本：验证无噪声场景下计算逻辑正确"""

from generate_sales_data import SalesDataGenerator
from event_study_analyzer import analyze_sales_data

print("="*60)
print("验证：无噪声场景下计算逻辑正确性")
print("="*60)

# 生成无噪声数据
generator = SalesDataGenerator(
    base_daily_sales=10000.0,
    pre_event_days=21,
    event_days=7,
    post_event_days=14
)

result = generator.generate(
    lift_multiplier=2.5,
    cannibalization_rate=0.3,
    noise_level=0.0  # 无噪声
)

df = result['data']
true_metrics = result['true_metrics']

print(f"\n活动期间: {true_metrics['event_start_date']} 至 {true_metrics['event_end_date']}")

print("\n【真实值（数据生成器预设）】")
print(f"  促销增量: ¥{true_metrics['total_lift']:,.2f}")
print(f"  消费透支: ¥{true_metrics['total_cannibalization']:,.2f}")
print(f"  净增量: ¥{true_metrics['net_lift']:,.2f}")

# 执行分析
analysis_result, analyzer = analyze_sales_data(
    df,
    event_start_date=true_metrics['event_start_date'],
    event_end_date=true_metrics['event_end_date']
)

print("\n【估算值（事件分析法计算）】")
print(f"  促销增量: ¥{analysis_result.total_lift:,.2f}")
print(f"  消费透支: ¥{analysis_result.total_cannibalization:,.2f}")
print(f"  净增量: ¥{analysis_result.net_lift:,.2f}")

print("\n【误差分析】")
tolerance = 15.0  # 15%容限

lift_error = abs(analysis_result.total_lift - true_metrics['total_lift']) / abs(true_metrics['total_lift']) * 100
cann_error = abs(analysis_result.total_cannibalization - true_metrics['total_cannibalization']) / abs(true_metrics['total_cannibalization']) * 100
net_error = abs(analysis_result.net_lift - true_metrics['net_lift']) / abs(true_metrics['net_lift']) * 100

print(f"  促销增量误差: {lift_error:.2f}%")
print(f"  消费透支误差: {cann_error:.2f}%")
print(f"  净增量误差: {net_error:.2f}%")

print("\n" + "="*60)
all_passed = lift_error < tolerance and cann_error < tolerance and net_error < tolerance
if all_passed:
    print("✓ 验证通过！无噪声场景下所有指标误差在15%以内")
    print("  这说明事件分析法的计算逻辑是正确的。")
else:
    print("✗ 验证失败！部分指标超出容限范围")
    if lift_error >= tolerance:
        print(f"  - 促销增量误差 {lift_error:.2f}% ≥ {tolerance}%")
    if cann_error >= tolerance:
        print(f"  - 消费透支误差 {cann_error:.2f}% ≥ {tolerance}%")
    if net_error >= tolerance:
        print(f"  - 净增量误差 {net_error:.2f}% ≥ {tolerance}%")
print("="*60)

# 生成报告
print("\n" + analyzer.generate_report(
    analysis_result,
    event_start_date=true_metrics['event_start_date'],
    event_end_date=true_metrics['event_end_date']
))

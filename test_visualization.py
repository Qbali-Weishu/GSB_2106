#!/usr/bin/env python3
"""测试可视化功能"""

import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt

from generate_sales_data import SalesDataGenerator
from event_study_analyzer import analyze_sales_data
from sales_visualizer import visualize_analysis
import os

print("="*60)
print("测试：可视化图表生成与标注正确性")
print("="*60)

# 创建输出目录
output_dir = 'test_output'
os.makedirs(output_dir, exist_ok=True)

# 生成模拟数据（无噪声，便于验证）
generator = SalesDataGenerator(
    base_daily_sales=10000.0,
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
print(f"\n【预设真实值】")
print(f"  促销增量: ¥{true_metrics['total_lift']:,.0f}")
print(f"  消费透支: ¥{true_metrics['total_cannibalization']:,.0f}")
print(f"  净增量: ¥{true_metrics['net_lift']:,.0f}")

# 执行分析
analysis_result, analyzer = analyze_sales_data(
    df,
    event_start_date=true_metrics['event_start_date'],
    event_end_date=true_metrics['event_end_date']
)

print(f"\n【分析估算值】")
print(f"  促销增量: ¥{analysis_result.total_lift:,.0f}")
print(f"  消费透支: ¥{analysis_result.total_cannibalization:,.0f}")
print(f"  净增量: ¥{analysis_result.net_lift:,.0f}")

# 生成可视化图表
print(f"\n正在生成可视化图表...")
figures = visualize_analysis(
    df, analysis_result,
    event_start_date=true_metrics['event_start_date'],
    event_end_date=true_metrics['event_end_date'],
    save_dir=output_dir
)

print(f"\n图表已保存到: {output_dir}/")
print(f"  - trend_chart.png: 趋势折线图（标注增量和透支）")
print(f"  - summary_chart.png: 汇总指标图")

# 验证图表内容
print("\n" + "="*60)
print("验证图表标注正确性")
print("="*60)

# 检查图表中应该包含的信息
print("\n【趋势图应包含的标注】")
print(f"  1. 实际销售额折线（蓝色实线）")
print(f"  2. 预测正常销售额折线（橙色虚线）")
print(f"  3. 活动期间背景色（浅黄色）")
print(f"  4. 促销增量区域（绿色填充）")
print(f"  5. 消费透支区域（红色填充）")
print(f"  6. 增量金额标注: ¥{analysis_result.total_lift:,.0f}")
print(f"  7. 透支金额标注: ¥{analysis_result.total_cannibalization:,.0f}")
print(f"  8. 净增量信息框: ¥{analysis_result.net_lift:,.0f}")

print("\n【汇总图应包含的标注】")
print(f"  1. 促销增量、消费透支、净增量柱状图对比")
print(f"  2. 增量与透支占比环形图")

print("\n" + "="*60)
print("✓ 可视化测试完成！")
print("  请查看生成的图表文件验证标注正确性。")
print("="*60)

# 关闭所有图表
plt.close('all')

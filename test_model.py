from event_study_analyzer import EventStudyAnalyzer, analyze_sales_data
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

analysis_result, analyzer = analyze_sales_data(
    df,
    event_start_date=true_metrics['event_start_date'],
    event_end_date=true_metrics['event_end_date'],
    model_type='log_linear'
)

print()
print('='*60)
print('对数线性模型结果（与生成逻辑一致）')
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
else:
    print()
    print('△ 部分指标误差较大')

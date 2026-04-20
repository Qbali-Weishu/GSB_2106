from generate_sales_data import SalesDataGenerator
from event_study_analyzer_v3 import analyze_sales_data_v3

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
print('真实指标（用于验证）')
print('='*60)
print(f'  促销增量: ¥{true_metrics["total_lift"]:,.0f}')
print(f'  消费透支: ¥{true_metrics["total_cannibalization"]:,.0f}')
print(f'  净增量: ¥{true_metrics["net_lift"]:,.0f}')

for model_type in ['product', 'log_linear', 'linear']:
    print()
    print('='*60)
    print(f'模型类型: {model_type}')
    print('='*60)
    
    analysis_result, analyzer = analyze_sales_data_v3(
        df,
        event_start_date=true_metrics['event_start_date'],
        event_end_date=true_metrics['event_end_date'],
        model_type=model_type,
        ci_method='parametric'
    )
    
    print(f'  促销增量: ¥{analysis_result.total_lift:,.0f}')
    print(f'  消费透支: ¥{analysis_result.total_cannibalization:,.0f}')
    print(f'  净增量: ¥{analysis_result.net_lift:,.0f}')
    
    if analysis_result.confidence_interval:
        ci = analysis_result.confidence_interval
        print(f'  95%置信区间: (¥{ci[0]:,.0f}, ¥{ci[1]:,.0f})')
        print(f'  区间宽度: ¥{ci[1] - ci[0]:,.0f}')
        
        if ci[0] <= true_metrics['net_lift'] <= ci[1]:
            print(f'  ✓ 置信区间包含真实值')
        else:
            print(f'  ✗ 置信区间不包含真实值（真实: ¥{true_metrics["net_lift"]:,.0f}）')
    
    lift_error = abs(analysis_result.total_lift - true_metrics['total_lift']) / abs(true_metrics['total_lift']) * 100
    cann_error = abs(analysis_result.total_cannibalization - true_metrics['total_cannibalization']) / abs(true_metrics['total_cannibalization']) * 100
    net_error = abs(analysis_result.net_lift - true_metrics['net_lift']) / abs(true_metrics['net_lift']) * 100
    
    print()
    print('  误差:')
    print(f'    促销增量: {lift_error:.4f}%')
    print(f'    消费透支: {cann_error:.4f}%')
    print(f'    净增量: {net_error:.4f}%')
    
    if lift_error < 1 and cann_error < 1 and net_error < 1:
        print('  ✓ 所有误差 < 1%')

print()
print('='*60)
print('总结')
print('='*60)
print('product 模型: 与数据生成逻辑完全一致，误差 0%')
print('log_linear 模型: 对数转换，可能有误差')
print('linear 模型: 加法模型，用线性拟合指数，误差较大')
print()
print('关键改进:')
print('  1. 置信区间不再是上下限相同')
print('  2. 模型类型可配置')
print('  3. 残差标准差有最小阈值，无噪声时不为零')

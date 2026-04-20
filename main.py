#!/usr/bin/env python3
"""
促销活动效果分析工具 - 主入口

使用事件分析法评估促销活动的真实增量效果，包括：
- 促销增量：活动期间实际销售额超出正常预测的部分
- 消费透支：促销后销售额低于正常水平的部分
- 净增量：促销增量 - 消费透支

功能模块：
1. 生成模拟销售数据（用于验证算法）
2. 执行事件分析法分析
3. 生成可视化图表
4. 验证计算逻辑正确性
"""

import argparse
import sys
import os
from datetime import datetime

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def generate_data_command(args):
    """生成模拟销售数据"""
    from generate_sales_data import SalesDataGenerator
    
    print("\n" + "="*60)
    print("生成模拟销售数据")
    print("="*60)
    
    generator = SalesDataGenerator(
        base_daily_sales=args.base_sales,
        start_date=args.start_date,
        pre_event_days=args.pre_days,
        event_days=args.event_days,
        post_event_days=args.post_days,
        weekly_pattern=not args.no_weekly
    )
    
    result = generator.generate(
        lift_multiplier=args.lift_multiplier,
        cannibalization_rate=args.cannibalization_rate,
        growth_rate=args.growth_rate,
        noise_level=args.noise_level
    )
    
    # 保存数据
    if args.output_csv:
        generator.save_to_csv(result, args.output_csv)
    if args.output_config:
        generator.save_config(result, args.output_config)
    
    # 打印摘要
    df = result['data']
    true_metrics = result['true_metrics']
    
    print(f"\n数据概览:")
    print(f"  总行数: {len(df)}")
    print(f"  日期范围: {df['date'].min().strftime('%Y-%m-%d')} 至 {df['date'].max().strftime('%Y-%m-%d')}")
    print(f"  活动期间: {true_metrics['event_start_date']} 至 {true_metrics['event_end_date']}")
    
    print(f"\n预设参数（用于验证）:")
    print(f"  促销增量倍数: {args.lift_multiplier}x")
    print(f"  透支比例: {args.cannibalization_rate*100:.0f}%")
    print(f"  噪声水平: {args.noise_level*100:.0f}%")
    
    print(f"\n真实指标（用于验证）:")
    print(f"  真实增量总额: ¥{true_metrics['total_lift']:,.2f}")
    print(f"  真实透支总额: ¥{true_metrics['total_cannibalization']:,.2f}")
    print(f"  真实净增量: ¥{true_metrics['net_lift']:,.2f}")
    
    return result


def analyze_command(args):
    """执行事件分析"""
    import pandas as pd
    from event_study_analyzer import analyze_sales_data
    from sales_visualizer import visualize_analysis
    import matplotlib.pyplot as plt
    
    print("\n" + "="*60)
    print("执行事件分析法分析")
    print("="*60)
    
    # 读取数据
    if args.input_csv:
        df = pd.read_csv(args.input_csv)
        print(f"已读取数据: {args.input_csv}")
    else:
        # 使用生成的模拟数据
        from generate_sales_data import SalesDataGenerator
        generator = SalesDataGenerator(
            base_daily_sales=10000.0,
            pre_event_days=21,
            event_days=7,
            post_event_days=14
        )
        result = generator.generate(
            lift_multiplier=2.5,
            cannibalization_rate=0.3,
            noise_level=0.03
        )
        df = result['data']
        args.event_start = result['true_metrics']['event_start_date']
        args.event_end = result['true_metrics']['event_end_date']
        print("使用默认模拟数据")
    
    print(f"\n活动期间: {args.event_start} 至 {args.event_end}")
    
    # 执行分析
    analysis_result, analyzer = analyze_sales_data(
        df,
        event_start_date=args.event_start,
        event_end_date=args.event_end,
        date_col=args.date_col,
        sales_col=args.sales_col
    )
    
    # 打印结果
    print(f"\n【分析结果】")
    print(f"  促销增量总额: ¥{analysis_result.total_lift:,.2f}")
    print(f"  消费透支总额: ¥{analysis_result.total_cannibalization:,.2f}")
    print(f"  净增量效果: ¥{analysis_result.net_lift:,.2f}")
    if analysis_result.confidence_interval and analysis_result.confidence_interval[0] is not None:
        print(f"  95% Bootstrap置信区间: (¥{analysis_result.confidence_interval[0]:,.2f}, ¥{analysis_result.confidence_interval[1]:,.2f})")
    
    # 生成报告
    report = analyzer.generate_report(
        analysis_result,
        event_start_date=args.event_start,
        event_end_date=args.event_end
    )
    print(report)
    
    # 保存报告
    if args.report_file:
        with open(args.report_file, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\n报告已保存: {args.report_file}")
    
    # 可视化
    if args.visualize:
        print("\n正在生成可视化图表...")
        figures = visualize_analysis(
            df, analysis_result,
            event_start_date=args.event_start,
            event_end_date=args.event_end,
            save_dir=args.output_dir if args.output_dir else None
        )
        
        if args.show_plot:
            plt.show()
        else:
            plt.close('all')
    
    return analysis_result, analyzer


def validate_command(args):
    """运行验证测试"""
    from validate_analysis import run_full_validation
    
    print("\n" + "="*60)
    print("运行验证测试")
    print("="*60)
    
    results = run_full_validation(output_dir=args.output_dir)
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description='促销活动效果分析工具 - 基于事件分析法',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 生成模拟销售数据
  python main.py generate --base-sales 10000 --lift-multiplier 2.5 --cannibalization-rate 0.3
  
  # 执行分析（使用模拟数据）
  python main.py analyze --visualize --show-plot
  
  # 执行分析（使用CSV数据）
  python main.py analyze --input-csv sales_data.csv --event-start 2025-01-15 --event-end 2025-01-21
  
  # 运行完整验证测试
  python main.py validate --output-dir validation_output
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # 生成数据子命令
    gen_parser = subparsers.add_parser('generate', help='生成模拟销售数据')
    gen_parser.add_argument('--base-sales', type=float, default=10000.0,
                           help='基准日销售额 (默认: 10000)')
    gen_parser.add_argument('--start-date', type=str, default='2025-01-01',
                           help='数据开始日期 (默认: 2025-01-01)')
    gen_parser.add_argument('--pre-days', type=int, default=21,
                           help='活动前天数 (默认: 21)')
    gen_parser.add_argument('--event-days', type=int, default=7,
                           help='活动持续天数 (默认: 7)')
    gen_parser.add_argument('--post-days', type=int, default=14,
                           help='活动后天数 (默认: 14)')
    gen_parser.add_argument('--lift-multiplier', type=float, default=2.5,
                           help='促销增量倍数，如2.5表示提升150% (默认: 2.5)')
    gen_parser.add_argument('--cannibalization-rate', type=float, default=0.3,
                           help='透支比例，如0.3表示透支30% (默认: 0.3)')
    gen_parser.add_argument('--growth-rate', type=float, default=0.0003,
                           help='日增长率 (默认: 0.0003)')
    gen_parser.add_argument('--noise-level', type=float, default=0.03,
                           help='噪声水平 (默认: 0.03)')
    gen_parser.add_argument('--no-weekly', action='store_true',
                           help='不使用周度模式')
    gen_parser.add_argument('--output-csv', type=str, default='sales_data.csv',
                           help='输出CSV文件名 (默认: sales_data.csv)')
    gen_parser.add_argument('--output-config', type=str, default='sales_config.json',
                           help='输出配置JSON文件名 (默认: sales_config.json)')
    
    # 分析子命令
    analyze_parser = subparsers.add_parser('analyze', help='执行事件分析法分析')
    analyze_parser.add_argument('--input-csv', type=str, default=None,
                               help='输入CSV数据文件（不指定则使用模拟数据）')
    analyze_parser.add_argument('--event-start', type=str, default=None,
                               help='活动开始日期 (格式: YYYY-MM-DD)')
    analyze_parser.add_argument('--event-end', type=str, default=None,
                               help='活动结束日期 (格式: YYYY-MM-DD)')
    analyze_parser.add_argument('--date-col', type=str, default='date',
                               help='日期列名 (默认: date)')
    analyze_parser.add_argument('--sales-col', type=str, default='actual_sales',
                               help='销售额列名 (默认: actual_sales)')
    analyze_parser.add_argument('--visualize', action='store_true',
                               help='生成可视化图表')
    analyze_parser.add_argument('--show-plot', action='store_true',
                               help='显示图表窗口')
    analyze_parser.add_argument('--output-dir', type=str, default='output',
                               help='输出目录 (默认: output)')
    analyze_parser.add_argument('--report-file', type=str, default='analysis_report.txt',
                               help='报告输出文件名 (默认: analysis_report.txt)')
    
    # 验证子命令
    validate_parser = subparsers.add_parser('validate', help='运行验证测试')
    validate_parser.add_argument('--output-dir', type=str, default='validation_output',
                                help='验证输出目录 (默认: validation_output)')
    
    # 解析参数
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    # 执行对应命令
    if args.command == 'generate':
        generate_data_command(args)
    elif args.command == 'analyze':
        # 检查必需参数
        if args.input_csv and (not args.event_start or not args.event_end):
            parser.error("使用--input-csv时必须指定--event-start和--event-end")
        analyze_command(args)
    elif args.command == 'validate':
        validate_command(args)


if __name__ == '__main__':
    main()

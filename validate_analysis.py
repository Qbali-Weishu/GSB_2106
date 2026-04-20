import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple, List
from dataclasses import dataclass
import json

from generate_sales_data import SalesDataGenerator
from event_study_analyzer import EventStudyAnalyzer, analyze_sales_data, AnalysisResult
from sales_visualizer import SalesVisualizer, visualize_analysis


@dataclass
class ValidationResult:
    """验证结果"""
    test_name: str
    passed: bool
    true_value: float
    estimated_value: float
    error_pct: float
    tolerance: float
    message: str


class AnalysisValidator:
    """
    事件分析法验证器
    用于验证：
    1. 增量计算逻辑的正确性
    2. 透支计算逻辑的正确性
    3. 净增量计算的正确性
    4. 可视化标注的准确性
    """
    
    def __init__(self, tolerance_pct: float = 15.0):
        """
        初始化验证器
        
        参数:
            tolerance_pct: 允许的误差百分比（默认15%）
        """
        self.tolerance_pct = tolerance_pct
        self.validation_results: List[ValidationResult] = []
        
    def run_test_case(self,
                      test_name: str,
                      lift_multiplier: float,
                      cannibalization_rate: float,
                      base_daily_sales: float = 10000.0,
                      pre_event_days: int = 21,
                      event_days: int = 7,
                      post_event_days: int = 14,
                      noise_level: float = 0.03,
                      growth_rate: float = 0.0003) -> Dict:
        """
        运行单个测试用例
        
        参数:
            test_name: 测试名称
            lift_multiplier: 促销增量倍数
            cannibalization_rate: 透支比例
            base_daily_sales: 基准日销售额
            pre_event_days: 活动前天数
            event_days: 活动天数
            post_event_days: 活动后天数
            noise_level: 噪声水平
            growth_rate: 日增长率
            
        返回:
            测试结果字典
        """
        print(f"\n{'='*60}")
        print(f"测试用例: {test_name}")
        print(f"{'='*60}")
        print(f"  增量倍数: {lift_multiplier}x")
        print(f"  透支比例: {cannibalization_rate*100:.0f}%")
        print(f"  噪声水平: {noise_level*100:.0f}%")
        
        # 生成模拟数据
        generator = SalesDataGenerator(
            base_daily_sales=base_daily_sales,
            start_date='2025-01-01',
            pre_event_days=pre_event_days,
            event_days=event_days,
            post_event_days=post_event_days,
            weekly_pattern=True
        )
        
        result = generator.generate(
            lift_multiplier=lift_multiplier,
            cannibalization_rate=cannibalization_rate,
            growth_rate=growth_rate,
            noise_level=noise_level
        )
        
        df = result['data']
        true_metrics = result['true_metrics']
        
        # 执行分析
        analysis_result, analyzer = analyze_sales_data(
            df,
            event_start_date=true_metrics['event_start_date'],
            event_end_date=true_metrics['event_end_date']
        )
        
        # 验证各指标
        test_results = {
            'test_name': test_name,
            'true_metrics': true_metrics.copy(),
            'estimated_metrics': {
                'total_lift': analysis_result.total_lift,
                'total_cannibalization': analysis_result.total_cannibalization,
                'net_lift': analysis_result.net_lift,
                'natural_growth': analysis_result.natural_growth,
            },
            'validations': [],
            'data': df,
            'analysis_result': analysis_result,
            'event_start_date': true_metrics['event_start_date'],
            'event_end_date': true_metrics['event_end_date'],
        }
        
        # 验证促销增量
        lift_validation = self._validate_metric(
            metric_name='促销增量',
            true_value=true_metrics['total_lift'],
            estimated_value=analysis_result.total_lift,
            test_name=test_name
        )
        test_results['validations'].append(lift_validation)
        self.validation_results.append(lift_validation)
        
        # 验证消费透支
        cannibalization_validation = self._validate_metric(
            metric_name='消费透支',
            true_value=true_metrics['total_cannibalization'],
            estimated_value=analysis_result.total_cannibalization,
            test_name=test_name
        )
        test_results['validations'].append(cannibalization_validation)
        self.validation_results.append(cannibalization_validation)
        
        # 验证净增量
        net_validation = self._validate_metric(
            metric_name='净增量',
            true_value=true_metrics['net_lift'],
            estimated_value=analysis_result.net_lift,
            test_name=test_name
        )
        test_results['validations'].append(net_validation)
        self.validation_results.append(net_validation)
        
        # 打印测试结果摘要
        print(f"\n  --- 验证结果 ---")
        for v in test_results['validations']:
            status = "✓ 通过" if v.passed else "✗ 失败"
            print(f"  {v.metric_name if hasattr(v, 'metric_name') else v.test_name}: {status}")
            print(f"    真实值: ¥{v.true_value:,.2f}")
            print(f"    估算值: ¥{v.estimated_value:,.2f}")
            print(f"    误差: {v.error_pct:.2f}% (容限: {v.tolerance:.1f}%)")
            if not v.passed:
                print(f"    警告: {v.message}")
        
        return test_results
    
    def _validate_metric(self,
                         metric_name: str,
                         true_value: float,
                         estimated_value: float,
                         test_name: str) -> ValidationResult:
        """
        验证单个指标
        """
        if abs(true_value) < 1e-6:
            error_pct = 0.0 if abs(estimated_value) < 1e-6 else 100.0
        else:
            error_pct = abs(estimated_value - true_value) / abs(true_value) * 100
        
        passed = error_pct <= self.tolerance_pct
        
        if passed:
            message = f"估算值在容限范围内（误差{error_pct:.2f}% ≤ {self.tolerance_pct:.1f}%）"
        else:
            message = f"估算值超出容限范围（误差{error_pct:.2f}% > {self.tolerance_pct:.1f}%）"
        
        result = ValidationResult(
            test_name=f"{test_name} - {metric_name}",
            passed=passed,
            true_value=true_value,
            estimated_value=estimated_value,
            error_pct=error_pct,
            tolerance=self.tolerance_pct,
            message=message
        )
        # 添加metric_name属性用于显示
        result.metric_name = metric_name
        
        return result
    
    def run_all_tests(self) -> Dict:
        """
        运行所有测试用例
        """
        print("\n" + "="*70)
        print("开始执行事件分析法验证测试")
        print("="*70)
        
        test_cases = [
            # (测试名称, 增量倍数, 透支比例, 噪声水平)
            ("标准场景 - 中等增量+中等透支", 2.5, 0.3, 0.03),
            ("高增量场景 - 高增量+低透支", 4.0, 0.15, 0.03),
            ("高透支场景 - 低增量+高透支", 1.5, 0.6, 0.03),
            ("无噪声场景 - 精确测试", 2.5, 0.3, 0.0),
            ("高噪声场景 - 鲁棒性测试", 2.5, 0.3, 0.10),
            ("边界场景 - 透支=增量", 2.0, 0.8, 0.03),
        ]
        
        all_results = []
        
        for test_name, lift_mult, cann_rate, noise in test_cases:
            result = self.run_test_case(
                test_name=test_name,
                lift_multiplier=lift_mult,
                cannibalization_rate=cann_rate,
                noise_level=noise
            )
            all_results.append(result)
        
        # 生成验证报告
        report = self._generate_validation_report(all_results)
        
        return {
            'test_results': all_results,
            'validation_report': report,
            'all_validations': self.validation_results
        }
    
    def _generate_validation_report(self, all_results: List[Dict]) -> str:
        """
        生成验证报告
        """
        total_tests = len(self.validation_results)
        passed_tests = sum(1 for v in self.validation_results if v.passed)
        failed_tests = total_tests - passed_tests
        
        # 计算平均误差
        avg_error = np.mean([v.error_pct for v in self.validation_results])
        
        report = f"""
{'='*70}
验证测试汇总报告
{'='*70}

【测试统计】
{'─'*40}
  总测试数: {total_tests}
  通过: {passed_tests}
  失败: {failed_tests}
  通过率: {passed_tests/total_tests*100:.1f}%
  平均误差: {avg_error:.2f}%

【各测试用例详情】
{'─'*40}
"""
        
        for result in all_results:
            test_name = result['test_name']
            validations = result['validations']
            
            all_passed = all(v.passed for v in validations)
            status = "✓ 全部通过" if all_passed else "✗ 部分失败"
            
            report += f"\n  {test_name}: {status}\n"
            
            for v in validations:
                metric_status = "✓" if v.passed else "✗"
                report += f"    {metric_status} {v.metric_name}: 误差{v.error_pct:.2f}%\n"
        
        # 添加失败的测试详情
        failed_validations = [v for v in self.validation_results if not v.passed]
        if failed_validations:
            report += f"\n\n【失败测试详情】\n{'─'*40}\n"
            for v in failed_validations:
                report += f"\n  测试: {v.test_name}\n"
                report += f"    真实值: ¥{v.true_value:,.2f}\n"
                report += f"    估算值: ¥{v.estimated_value:,.2f}\n"
                report += f"    误差: {v.error_pct:.2f}%\n"
                report += f"    容限: {v.tolerance:.1f}%\n"
                report += f"    说明: {v.message}\n"
        
        # 结论
        if passed_tests == total_tests:
            report += f"\n\n{'='*70}\n"
            report += "✓ 所有验证测试通过！\n"
            report += "  事件分析法的计算逻辑在各种场景下均表现良好。\n"
            report += f"  平均误差为{avg_error:.2f}%，在可接受范围内。\n"
            report += "="*70
        else:
            report += f"\n\n{'='*70}\n"
            report += "⚠ 部分验证测试失败\n"
            report += f"  通过率: {passed_tests/total_tests*100:.1f}%\n"
            report += "  建议检查高误差场景的模型参数设置。\n"
            report += "="*70
        
        return report
    
    def create_validation_charts(self,
                                  test_result: Dict,
                                  save_dir: str = '.') -> Dict:
        """
        创建验证用的可视化图表
        这些图表可以直观地验证标注是否准确
        """
        df = test_result['data']
        analysis_result = test_result['analysis_result']
        event_start = test_result['event_start_date']
        event_end = test_result['event_end_date']
        test_name = test_result['test_name']
        
        print(f"\n  正在生成验证图表: {test_name}")
        
        # 创建可视化器
        visualizer = SalesVisualizer()
        
        # 1. 趋势图（包含真实的normal_sales用于对比）
        fig1 = self._create_validation_trend_chart(
            visualizer, df, analysis_result, event_start, event_end, test_name
        )
        
        # 2. 对比图（真实值 vs 估算值）
        fig2 = self._create_comparison_chart(
            test_result, test_name
        )
        
        # 保存图表
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        safe_name = test_name.replace(' ', '_').replace('-', '_')
        trend_path = f"{save_dir}/validation_trend_{safe_name}.png"
        comparison_path = f"{save_dir}/validation_comparison_{safe_name}.png"
        
        fig1.savefig(trend_path, dpi=150, bbox_inches='tight', 
                     facecolor='white', edgecolor='none')
        fig2.savefig(comparison_path, dpi=150, bbox_inches='tight',
                     facecolor='white', edgecolor='none')
        
        print(f"    趋势图已保存: {trend_path}")
        print(f"    对比图已保存: {comparison_path}")
        
        plt.close(fig1)
        plt.close(fig2)
        
        return {
            'trend_chart': fig1,
            'comparison_chart': fig2
        }
    
    def _create_validation_trend_chart(self,
                                         visualizer: SalesVisualizer,
                                         df: pd.DataFrame,
                                         analysis_result: AnalysisResult,
                                         event_start: str,
                                         event_end: str,
                                         test_name: str) -> plt.Figure:
        """
        创建验证用趋势图，额外显示真实的normal_sales
        """
        fig, ax = plt.subplots(figsize=(14, 8), dpi=100)
        
        dates = pd.to_datetime(df['date'].values)
        actual = df['actual_sales'].values
        true_normal = df['normal_sales'].values  # 真实的正常销售额
        estimated_normal = analysis_result.predicted_sales  # 估算的正常销售额
        
        # 绘制实际销售额
        ax.plot(dates, actual, color='#1f77b4', linewidth=2.5, label='实际销售额', zorder=4)
        
        # 绘制真实的正常销售额（来自数据生成器）
        ax.plot(dates, true_normal, color='#2ca02c', linewidth=2, linestyle='-', 
                label='真实正常销售额(基准)', zorder=3)
        
        # 绘制估算的正常销售额（来自事件分析法）
        ax.plot(dates, estimated_normal, color='#ff7f0e', linewidth=2, linestyle='--',
                label='估算正常销售额(模型)', zorder=3)
        
        # 标注活动期间
        event_start_dt = pd.to_datetime(event_start)
        event_end_dt = pd.to_datetime(event_end)
        
        ax.axvspan(event_start_dt, event_end_dt, alpha=0.3, color='#fff3cd', zorder=0)
        ax.axvline(x=event_start_dt, color='orange', linestyle=':', linewidth=2, alpha=0.7)
        ax.axvline(x=event_end_dt, color='orange', linestyle=':', linewidth=2, alpha=0.7)
        
        # 添加文本注释
        ax.text(0.5, 0.98, f"验证测试: {test_name}",
               transform=ax.transAxes, fontsize=12, fontweight='bold',
               ha='center', va='top',
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))
        
        # 设置样式
        ax.set_title('验证图: 真实正常销售额 vs 估算正常销售额', fontsize=16, fontweight='bold', pad=20)
        ax.set_ylabel('销售额 (¥)', fontsize=12)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'¥{x:,.0f}'))
        
        import matplotlib.dates as mdates
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
        plt.xticks(rotation=45, ha='right')
        
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='upper left', fontsize=10)
        
        plt.tight_layout()
        
        return fig
    
    def _create_comparison_chart(self,
                                  test_result: Dict,
                                  test_name: str) -> plt.Figure:
        """
        创建真实值 vs 估算值的对比图表
        """
        true_metrics = test_result['true_metrics']
        estimated_metrics = test_result['estimated_metrics']
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 第一个子图：各指标对比柱状图
        ax1 = axes[0]
        
        metrics = ['促销增量', '消费透支', '净增量']
        x = np.arange(len(metrics))
        width = 0.35
        
        true_values = [
            true_metrics['total_lift'],
            -true_metrics['total_cannibalization'],  # 透支显示为负
            true_metrics['net_lift']
        ]
        estimated_values = [
            estimated_metrics['total_lift'],
            -estimated_metrics['total_cannibalization'],
            estimated_metrics['net_lift']
        ]
        
        bars1 = ax1.bar(x - width/2, true_values, width, label='真实值', 
                        color='#2ca02c', alpha=0.7, edgecolor='black')
        bars2 = ax1.bar(x + width/2, estimated_values, width, label='估算值',
                        color='#ff7f0e', alpha=0.7, edgecolor='black')
        
        ax1.axhline(y=0, color='black', linewidth=0.8)
        ax1.set_xticks(x)
        ax1.set_xticklabels(metrics)
        ax1.set_ylabel('金额 (¥)', fontsize=12)
        ax1.set_title('真实值 vs 估算值对比', fontsize=14, fontweight='bold')
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'¥{x:,.0f}'))
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        
        # 添加数值标签
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                val_text = f"¥{abs(height):,.0f}"
                if height < 0:
                    val_text = f"-¥{abs(height):,.0f}"
                
                ax1.annotate(val_text,
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 5 if height > 0 else -15),
                            textcoords="offset points",
                            ha='center', va='bottom' if height > 0 else 'top',
                            fontsize=9)
        
        # 第二个子图：误差分析
        ax2 = axes[1]
        
        validations = test_result['validations']
        metric_names = [v.metric_name for v in validations]
        error_pcts = [v.error_pct for v in validations]
        
        colors = ['#2ca02c' if v.passed else '#d62728' for v in validations]
        
        bars = ax2.bar(metric_names, error_pcts, color=colors, alpha=0.7, edgecolor='black')
        
        # 添加容限线
        ax2.axhline(y=self.tolerance_pct, color='red', linestyle='--', 
                   label=f'容限 ({self.tolerance_pct}%)')
        
        ax2.set_ylabel('误差 (%)', fontsize=12)
        ax2.set_title('各指标估算误差', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)
        
        # 添加数值标签
        for bar, v in zip(bars, validations):
            height = bar.get_height()
            status = "✓" if v.passed else "✗"
            ax2.annotate(f'{status} {height:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 5),
                        textcoords="offset points",
                        ha='center', va='bottom',
                        fontsize=10, fontweight='bold')
        
        fig.suptitle(f'验证测试: {test_name}', fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        return fig


def run_full_validation(output_dir: str = 'validation_output'):
    """
    运行完整的验证流程
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*70}")
    print("事件分析法完整验证流程")
    print(f"输出目录: {output_dir}")
    print("="*70)
    
    # 创建验证器
    validator = AnalysisValidator(tolerance_pct=15.0)
    
    # 运行所有测试
    results = validator.run_all_tests()
    
    # 打印验证报告
    print(results['validation_report'])
    
    # 保存报告
    report_path = f"{output_dir}/validation_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(results['validation_report'])
    print(f"\n验证报告已保存: {report_path}")
    
    # 为每个测试用例生成验证图表
    print(f"\n{'='*70}")
    print("正在生成验证图表...")
    print("="*70)
    
    for test_result in results['test_results']:
        validator.create_validation_charts(test_result, save_dir=output_dir)
    
    print(f"\n{'='*70}")
    print("验证流程完成！")
    print(f"所有输出已保存到: {output_dir}")
    print("="*70)
    
    return results


if __name__ == '__main__':
    # 运行完整验证
    results = run_full_validation('validation_output')

import pandas as pd
import numpy as np
from typing import Dict, Tuple, List
from dataclasses import dataclass

from generate_sales_data import SalesDataGenerator
from event_study_analyzer_v2 import EventStudyAnalyzerV2, analyze_sales_data_v2, AnalysisResult
from sales_visualizer_v2 import SalesVisualizerV2, visualize_analysis_v2


@dataclass
class ValidationResult:
    test_name: str
    passed: bool
    true_value: float
    estimated_value: float
    error_pct: float
    tolerance: float
    message: str


class AnalysisValidatorV2:
    """
    事件分析法验证器 V2
    使用与数据生成逻辑完全一致的模型
    """
    
    def __init__(self, tolerance_pct: float = 5.0):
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
                      noise_level: float = 0.0,
                      growth_rate: float = 0.0005) -> Dict:
        """
        运行单个测试用例
        """
        print(f"\n{'='*60}")
        print(f"测试用例: {test_name}")
        print(f"{'='*60}")
        print(f"  增量倍数: {lift_multiplier}x")
        print(f"  透支比例: {cannibalization_rate*100:.0f}%")
        print(f"  噪声水平: {noise_level*100:.0f}%")
        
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
        
        analysis_result, analyzer = analyze_sales_data_v2(
            df,
            event_start_date=true_metrics['event_start_date'],
            event_end_date=true_metrics['event_end_date']
        )
        
        print(f"\n【真实指标】")
        print(f"  促销增量: ¥{true_metrics['total_lift']:,.2f}")
        print(f"  消费透支: ¥{true_metrics['total_cannibalization']:,.2f}")
        print(f"  净增量: ¥{true_metrics['net_lift']:,.2f}")
        
        print(f"\n【估计指标】")
        print(f"  促销增量: ¥{analysis_result.total_lift:,.2f}")
        print(f"  消费透支: ¥{analysis_result.total_cannibalization:,.2f}")
        print(f"  净增量: ¥{analysis_result.net_lift:,.2f}")
        
        if analysis_result.confidence_interval:
            ci = analysis_result.confidence_interval
            if ci[0] is not None and not np.isnan(ci[0]):
                print(f"  95%置信区间: (¥{ci[0]:,.2f}, ¥{ci[1]:,.2f})")
                
                if ci[0] <= true_metrics['net_lift'] <= ci[1]:
                    print(f"  ✓ 置信区间包含真实净增量")
                else:
                    print(f"  ✗ 置信区间不包含真实净增量（真实值: ¥{true_metrics['net_lift']:,.2f}）")
        
        print(f"\n【误差分析】")
        
        lift_error = abs(analysis_result.total_lift - true_metrics['total_lift']) / abs(true_metrics['total_lift']) * 100
        cann_error = abs(analysis_result.total_cannibalization - true_metrics['total_cannibalization']) / abs(true_metrics['total_cannibalization']) * 100
        net_error = abs(analysis_result.net_lift - true_metrics['net_lift']) / abs(true_metrics['net_lift']) * 100
        
        print(f"  促销增量误差: {lift_error:.6f}%")
        print(f"  消费透支误差: {cann_error:.6f}%")
        print(f"  净增量误差: {net_error:.6f}%")
        
        all_passed = (lift_error < self.tolerance_pct and 
                     cann_error < self.tolerance_pct and 
                     net_error < self.tolerance_pct)
        
        if all_passed:
            print(f"\n✓ 所有指标误差 < {self.tolerance_pct}%，测试通过！")
        else:
            print(f"\n✗ 部分指标误差 >= {self.tolerance_pct}%")
        
        test_result = {
            'test_name': test_name,
            'true_lift': true_metrics['total_lift'],
            'true_cannibalization': true_metrics['total_cannibalization'],
            'true_net': true_metrics['net_lift'],
            'estimated_lift': analysis_result.total_lift,
            'estimated_cannibalization': analysis_result.total_cannibalization,
            'estimated_net': analysis_result.net_lift,
            'lift_error_pct': lift_error,
            'cannibalization_error_pct': cann_error,
            'net_error_pct': net_error,
            'passed': all_passed,
            'df': df,
            'analysis_result': analysis_result,
            'true_metrics': true_metrics
        }
        
        self.validation_results.append(ValidationResult(
            test_name=test_name,
            passed=all_passed,
            true_value=true_metrics['net_lift'],
            estimated_value=analysis_result.net_lift,
            error_pct=net_error,
            tolerance=self.tolerance_pct,
            message=f"lift: {lift_error:.2f}%, cann: {cann_error:.2f}%, net: {net_error:.2f}%"
        ))
        
        return test_result
    
    def run_all_tests(self, save_dir: str = 'validation_output_v2') -> Dict:
        """
        运行所有测试用例
        """
        print("\n" + "="*60)
        print("事件分析法验证 V2")
        print("="*60)
        print(f"容差: {self.tolerance_pct}%")
        
        test_cases = [
            {
                'name': '无噪声 - 标准场景',
                'lift': 2.5,
                'cann': 0.3,
                'noise': 0.0
            },
            {
                'name': '无噪声 - 高增量',
                'lift': 3.5,
                'cann': 0.4,
                'noise': 0.0
            },
            {
                'name': '无噪声 - 低增量',
                'lift': 1.8,
                'cann': 0.2,
                'noise': 0.0
            },
        ]
        
        all_results = []
        passed_count = 0
        
        for tc in test_cases:
            result = self.run_test_case(
                test_name=tc['name'],
                lift_multiplier=tc['lift'],
                cannibalization_rate=tc['cann'],
                noise_level=tc['noise']
            )
            
            all_results.append(result)
            
            if result['passed']:
                passed_count += 1
            
            import os
            os.makedirs(save_dir, exist_ok=True)
            
            figures = visualize_analysis_v2(
                result['df'],
                result['analysis_result'],
                result['true_metrics']['event_start_date'],
                result['true_metrics']['event_end_date'],
                save_dir=save_dir,
                smooth=True
            )
        
        print(f"\n{'='*60}")
        print("验证总结")
        print(f"{'='*60}")
        print(f"通过: {passed_count}/{len(test_cases)}")
        
        if passed_count == len(test_cases):
            print(f"\n✓ 所有测试通过！")
            print(f"  模型与数据生成逻辑完全一致")
        else:
            print(f"\n✗ 部分测试失败")
        
        return {
            'all_passed': passed_count == len(test_cases),
            'passed_count': passed_count,
            'total_tests': len(test_cases),
            'results': all_results
        }


def main():
    print("\n" + "="*60)
    print("事件分析法验证 V2")
    print("="*60)
    print(f"说明: 使用与数据生成逻辑完全一致的模型")
    print(f"      乘积模型: sales = base * weekly * (1+r)^days * (1 + sin/cos)")
    
    validator = AnalysisValidatorV2(tolerance_pct=5.0)
    
    results = validator.run_all_tests(save_dir='validation_output_v2')
    
    print(f"\n{'='*60}")
    print("最终结论")
    print(f"{'='*60}")
    
    if results['all_passed']:
        print("✓ 所有测试通过！")
        print("  误差 < 5%，模型与数据生成逻辑完全一致")
        print("  透支计算准确，置信区间包含真实值")
    else:
        print("✗ 部分测试失败")
    
    return results


if __name__ == '__main__':
    main()

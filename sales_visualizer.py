import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from typing import Optional, Tuple, Dict, Any
import warnings
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False


class SalesVisualizer:
    """
    销售数据可视化器
    用于生成事件分析法的趋势折线图，标注增量效果和透支效应
    """
    
    def __init__(self, figsize: Tuple[int, int] = (14, 8)):
        """
        初始化可视化器
        
        参数:
            figsize: 图表尺寸
        """
        # 输入校验
        if not isinstance(figsize, tuple) or len(figsize) != 2:
            raise ValueError(f"figsize必须是包含两个元素的元组，当前值: {figsize}")
        if figsize[0] <= 0 or figsize[1] <= 0:
            raise ValueError(f"figsize的元素必须为正数，当前值: {figsize}")
            
        self.figsize = figsize
        self.colors = {
            'actual': '#1f77b4',           # 蓝色 - 实际销售额
            'predicted': '#ff7f0e',        # 橙色 - 预测正常销售额
            'lift': '#2ca02c',              # 绿色 - 促销增量
            'cannibalization': '#d62728',  # 红色 - 透支效应
            'event_period': '#fff3cd',     # 浅黄色 - 活动期间
            'pre_event': '#e7f3ff',        # 浅蓝 - 活动前
            'post_event': '#f8f9fa'        # 浅灰 - 活动后
        }
    
    def _calculate_dynamic_offsets(self, 
                                    y_data: np.ndarray,
                                    direction: str = 'up') -> Tuple[float, float]:
        """
        动态计算标注的偏移量
        
        参数:
            y_data: Y轴数据
            direction: 'up' 表示在数据上方标注，'down' 表示在数据下方标注
            
        返回:
            (箭头位置偏移, 文字位置偏移) - 相对于数据范围的比例
        """
        if len(y_data) == 0:
            return 0.0, 0.0
        
        y_min = np.min(y_data)
        y_max = np.max(y_data)
        y_range = y_max - y_min
        
        # 处理所有值相同的情况
        if y_range <= 1e-10:
            y_range = max(abs(y_max) * 0.1, 100.0)
        
        # 根据范围大小计算相对偏移
        # 对于大数值（如销售额），使用相对比例
        # 对于小数值，使用固定偏移
        
        # 计算相对偏移比例（基于数据范围）
        if direction == 'up':
            # 上方标注：箭头位置在数据上方5%处，文字位置在数据上方15%处
            arrow_offset = y_range * 0.03
            text_offset = y_range * 0.12
        else:
            # 下方标注：箭头位置在数据下方5%处，文字位置在数据下方15%处
            arrow_offset = y_range * 0.03
            text_offset = y_range * 0.12
        
        return arrow_offset, text_offset
    
    def create_trend_chart(self,
                           df: pd.DataFrame,
                           analysis_result: Any,
                           event_start_date: str,
                           event_end_date: str,
                           date_col: str = 'date',
                           sales_col: str = 'actual_sales',
                           show_annotations: bool = True,
                           save_path: Optional[str] = None) -> plt.Figure:
        """
        创建趋势折线图
        
        参数:
            df: 包含销售数据的DataFrame
            analysis_result: 分析结果对象（来自EventStudyAnalyzer）
            event_start_date: 活动开始日期
            event_end_date: 活动结束日期
            date_col: 日期列名
            sales_col: 销售额列名
            show_annotations: 是否显示标注
            save_path: 保存路径（可选）
            
        返回:
            matplotlib Figure对象
        """
        # 输入校验
        if not isinstance(df, pd.DataFrame):
            raise ValueError(f"df必须是DataFrame，当前类型: {type(df)}")
        
        required_cols = [date_col, sales_col]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"列 '{col}' 不存在于DataFrame中，可用列: {list(df.columns)}")
        
        if analysis_result is None:
            raise ValueError("analysis_result不能为空")
        
        # 准备数据
        df = df.copy()
        try:
            df[date_col] = pd.to_datetime(df[date_col])
        except Exception as e:
            raise ValueError(f"无法将列 '{date_col}' 转换为日期类型: {str(e)}")
        
        df = df.sort_values(date_col).reset_index(drop=True)
        
        dates = df[date_col].values
        actual_sales = df[sales_col].values
        predicted_sales = analysis_result.predicted_sales
        
        if len(dates) != len(predicted_sales):
            raise ValueError(f"数据长度不匹配：dates({len(dates)}) != predicted_sales({len(predicted_sales)})")
        
        # 转换日期格式
        try:
            event_start = pd.to_datetime(event_start_date)
            event_end = pd.to_datetime(event_end_date)
        except Exception as e:
            raise ValueError(f"无法解析活动日期: {str(e)}")
        
        # 找到活动期间的索引
        event_mask = (df[date_col] >= event_start) & (df[date_col] <= event_end)
        post_event_mask = df[date_col] > event_end
        
        event_indices = np.where(event_mask)[0]
        post_event_indices = np.where(post_event_mask)[0]
        
        # 创建图表
        fig, ax = plt.subplots(figsize=self.figsize, dpi=100)
        
        # 绘制背景区域
        self._add_period_background(ax, dates, event_start, event_end)
        
        # 绘制折线
        line_actual, = ax.plot(dates, actual_sales, color=self.colors['actual'], 
                               linewidth=2.5, label='实际销售额', zorder=3)
        line_predicted, = ax.plot(dates, predicted_sales, color=self.colors['predicted'], 
                                  linewidth=2, linestyle='--', label='预测正常销售额', zorder=3)
        
        # 填充增量区域（活动期间）
        self._fill_lift_area(ax, dates, actual_sales, predicted_sales, event_mask)
        
        # 填充透支区域（活动后）
        self._fill_cannibalization_area(ax, dates, actual_sales, predicted_sales, 
                                        post_event_mask, post_event_indices)
        
        # 添加标注
        if show_annotations:
            self._add_annotations(ax, analysis_result, dates, actual_sales, predicted_sales,
                                  event_start, event_end, event_indices, post_event_indices)
        
        # 设置图表样式
        self._style_chart(ax, fig, event_start, event_end, analysis_result)
        
        # 保存图表
        if save_path:
            try:
                plt.savefig(save_path, dpi=150, bbox_inches='tight', 
                            facecolor='white', edgecolor='none')
                print(f"图表已保存到: {save_path}")
            except Exception as e:
                warnings.warn(f"保存图表失败: {str(e)}")
        
        return fig
    
    def _add_period_background(self, ax, dates, event_start, event_end):
        """添加期间背景色"""
        # 活动前
        ax.axvspan(dates[0], event_start, alpha=0.3, color=self.colors['pre_event'], zorder=0)
        # 活动期间
        ax.axvspan(event_start, event_end, alpha=0.5, color=self.colors['event_period'], zorder=0)
        # 活动后
        ax.axvspan(event_end, dates[-1], alpha=0.3, color=self.colors['post_event'], zorder=0)
    
    def _fill_lift_area(self, ax, dates, actual, predicted, event_mask):
        """填充增量区域"""
        event_dates = dates[event_mask]
        event_actual = actual[event_mask]
        event_predicted = predicted[event_mask]
        
        # 增量区域：实际 > 预测的部分
        lift_mask = event_actual > event_predicted
        
        if lift_mask.any():
            ax.fill_between(event_dates[lift_mask], 
                           event_predicted[lift_mask], 
                           event_actual[lift_mask],
                           alpha=0.4, color=self.colors['lift'], zorder=1)
    
    def _fill_cannibalization_area(self, ax, dates, actual, predicted, 
                                    post_event_mask, post_event_indices):
        """填充透支区域"""
        if len(post_event_indices) == 0:
            return
            
        post_dates = dates[post_event_mask]
        post_actual = actual[post_event_mask]
        post_predicted = predicted[post_event_mask]
        
        # 透支区域：实际 < 预测的部分
        cannibalization_mask = post_actual < post_predicted
        
        if cannibalization_mask.any():
            ax.fill_between(post_dates[cannibalization_mask],
                           post_actual[cannibalization_mask],
                           post_predicted[cannibalization_mask],
                           alpha=0.4, color=self.colors['cannibalization'], zorder=1)
    
    def _add_annotations(self, ax, analysis_result, dates, actual, predicted,
                         event_start, event_end, event_indices, post_event_indices):
        """添加文字标注（使用动态偏移量）"""
        # 获取所有数据的范围用于计算偏移
        all_y_data = np.concatenate([actual, predicted])
        
        # 标注活动期间增量
        if len(event_indices) > 0 and analysis_result.total_lift > 0:
            mid_event_idx = event_indices[len(event_indices) // 2]
            mid_event_date = dates[mid_event_idx]
            
            # 获取活动期间的实际和预测值
            event_actual = actual[event_indices]
            event_predicted = predicted[event_indices]
            
            # 找到增量区域的最高点（实际与预测的差异最大处）
            lift_values = event_actual - event_predicted
            max_lift_idx = np.argmax(lift_values)
            
            # 箭头指向最大增量处的实际值
            arrow_y = event_actual[max_lift_idx]
            
            # 动态计算偏移量
            arrow_offset, text_offset = self._calculate_dynamic_offsets(all_y_data, direction='up')
            
            # 文字位置在数据上方
            text_y = arrow_y + text_offset
            
            # 增量标注
            lift_text = f"促销增量\n¥{analysis_result.total_lift:,.0f}"
            ax.annotate(lift_text,
                       xy=(mid_event_date, arrow_y),
                       xytext=(mid_event_date, text_y),
                       ha='center', va='bottom',
                       fontsize=11, fontweight='bold',
                       color=self.colors['lift'],
                       arrowprops=dict(arrowstyle='->', color=self.colors['lift'], lw=2, 
                                      connectionstyle='arc3,rad=0.1'),
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9,
                                edgecolor=self.colors['lift'], lw=1))
        
        # 标注活动后透支
        if len(post_event_indices) > 0 and analysis_result.total_cannibalization > 0:
            mid_post_idx = post_event_indices[len(post_event_indices) // 2]
            mid_post_date = dates[mid_post_idx]
            
            # 获取活动后的数据
            post_actual = actual[post_event_indices]
            post_predicted = predicted[post_event_indices]
            
            # 找到透支区域的最低点（预测与实际的差异最大处）
            cannibalization_values = post_predicted - post_actual
            
            # 只有当有显著透支时才标注
            if np.max(cannibalization_values) > 0:
                max_cann_idx = np.argmax(cannibalization_values)
                
                # 箭头指向最大透支处的实际值
                arrow_y = post_actual[max_cann_idx]
                
                # 动态计算偏移量
                arrow_offset, text_offset = self._calculate_dynamic_offsets(all_y_data, direction='down')
                
                # 文字位置在数据下方
                text_y = arrow_y - text_offset
                
                cannibalization_text = f"消费透支\n¥{analysis_result.total_cannibalization:,.0f}"
                ax.annotate(cannibalization_text,
                           xy=(mid_post_date, arrow_y),
                           xytext=(mid_post_date, text_y),
                           ha='center', va='top',
                           fontsize=11, fontweight='bold',
                           color=self.colors['cannibalization'],
                           arrowprops=dict(arrowstyle='->', color=self.colors['cannibalization'], lw=2,
                                          connectionstyle='arc3,rad=-0.1'),
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9,
                                    edgecolor=self.colors['cannibalization'], lw=1))
    
    def _style_chart(self, ax, fig, event_start, event_end, analysis_result):
        """设置图表样式"""
        # 标题
        ax.set_title('促销活动效果分析 - 事件分析法', 
                    fontsize=16, fontweight='bold', pad=20)
        
        # Y轴
        ax.set_ylabel('销售额 (¥)', fontsize=12)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'¥{x:,.0f}'))
        
        # X轴日期格式
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
        plt.xticks(rotation=45, ha='right')
        
        # 网格
        ax.grid(True, alpha=0.3, linestyle='--', zorder=0)
        
        # 添加活动期间标注
        ax.axvline(x=event_start, color='orange', linestyle=':', linewidth=2, alpha=0.7)
        ax.axvline(x=event_end, color='orange', linestyle=':', linewidth=2, alpha=0.7)
        
        # 添加净增量信息框
        if analysis_result.confidence_interval:
            ci_lower, ci_upper = analysis_result.confidence_interval
            if ci_lower is not None and ci_upper is not None:
                net_lift_text = f"净增量: ¥{analysis_result.net_lift:,.0f}\n95%CI: (¥{ci_lower:,.0f}, ¥{ci_upper:,.0f})"
            else:
                net_lift_text = f"净增量: ¥{analysis_result.net_lift:,.0f}"
        else:
            net_lift_text = f"净增量: ¥{analysis_result.net_lift:,.0f}"
        
        if analysis_result.net_lift > 0:
            net_color = self.colors['lift']
            net_symbol = "✓"
        else:
            net_color = self.colors['cannibalization']
            net_symbol = "⚠"
            
        props = dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor=net_color, lw=2)
        ax.text(0.02, 0.98, f"{net_symbol} {net_lift_text}", 
               transform=ax.transAxes, fontsize=11, fontweight='bold',
               verticalalignment='top', bbox=props, color=net_color)
        
        # 创建自定义图例
        legend_elements = [
            Line2D([0], [0], color=self.colors['actual'], lw=2.5, label='实际销售额'),
            Line2D([0], [0], color=self.colors['predicted'], lw=2, linestyle='--', 
                   label='预测正常销售额'),
            Patch(facecolor=self.colors['lift'], alpha=0.4, edgecolor='none', 
                  label='促销增量区域'),
            Patch(facecolor=self.colors['cannibalization'], alpha=0.4, edgecolor='none', 
                  label='消费透支区域'),
            Patch(facecolor=self.colors['event_period'], alpha=0.5, edgecolor='orange', 
                  label='促销活动期间'),
        ]
        
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10, 
                 framealpha=0.9, borderpad=1)
        
        # 调整布局
        plt.tight_layout()
    
    def create_summary_chart(self,
                             analysis_result: Any,
                             save_path: Optional[str] = None) -> plt.Figure:
        """
        创建汇总指标图表（柱状图）
        
        参数:
            analysis_result: 分析结果对象
            save_path: 保存路径
            
        返回:
            matplotlib Figure对象
        """
        if analysis_result is None:
            raise ValueError("analysis_result不能为空")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 第一个子图：各指标对比
        ax1 = axes[0]
        metrics = ['促销增量', '消费透支', '净增量']
        values = [analysis_result.total_lift, 
                 -analysis_result.total_cannibalization,  # 透支显示为负数
                 analysis_result.net_lift]
        colors = [self.colors['lift'], self.colors['cannibalization'],
                 self.colors['lift'] if analysis_result.net_lift > 0 else self.colors['cannibalization']]
        
        bars = ax1.bar(metrics, values, color=colors, alpha=0.7, edgecolor='black', linewidth=1)
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            val_text = f"¥{abs(height):,.0f}"
            if height < 0:
                val_text = f"-¥{abs(height):,.0f}"
            
            # 根据值的正负确定标签位置
            y_offset = 10 if height > 0 else -15
            va = 'bottom' if height > 0 else 'top'
            
            ax1.annotate(val_text,
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, y_offset),
                        textcoords="offset points",
                        ha='center', va=va,
                        fontsize=11, fontweight='bold')
        
        ax1.axhline(y=0, color='black', linewidth=0.8)
        ax1.set_title('关键指标对比', fontsize=14, fontweight='bold')
        ax1.set_ylabel('金额 (¥)', fontsize=12)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'¥{x:,.0f}'))
        ax1.grid(axis='y', alpha=0.3)
        
        # 第二个子图：增量与透支占比
        ax2 = axes[1]
        total = analysis_result.total_lift + analysis_result.total_cannibalization
        if total > 0:
            lift_pct = analysis_result.total_lift / total * 100
            cannibalization_pct = analysis_result.total_cannibalization / total * 100
            
            labels = [f'促销增量\n{lift_pct:.1f}%', 
                     f'消费透支\n{cannibalization_pct:.1f}%']
            sizes = [analysis_result.total_lift, analysis_result.total_cannibalization]
            colors_pie = [self.colors['lift'], self.colors['cannibalization']]
            
            pie_result = ax2.pie(sizes, labels=labels, colors=colors_pie,
                                 autopct='', startangle=90, 
                                 wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2))
            # 兼容不同版本matplotlib：pie返回2或3个值
            wedges = pie_result[0]
            texts = pie_result[1]
            
            # 添加中心文字
            ax2.text(0, 0, f'总规模\n¥{total:,.0f}', 
                    ha='center', va='center', fontsize=12, fontweight='bold')
            
            ax2.set_title('增量与透支占比', fontsize=14, fontweight='bold')
        else:
            ax2.text(0.5, 0.5, '无有效数据\n(增量或透支为0)', 
                    ha='center', va='center', fontsize=12, transform=ax2.transAxes)
            ax2.set_title('增量与透支占比', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            try:
                plt.savefig(save_path, dpi=150, bbox_inches='tight', 
                            facecolor='white', edgecolor='none')
                print(f"汇总图表已保存到: {save_path}")
            except Exception as e:
                warnings.warn(f"保存图表失败: {str(e)}")
        
        return fig


def visualize_analysis(df: pd.DataFrame,
                       analysis_result: Any,
                       event_start_date: str,
                       event_end_date: str,
                       save_dir: Optional[str] = None) -> Dict[str, plt.Figure]:
    """
    便捷函数：执行完整可视化
    
    参数:
        df: 销售数据DataFrame
        analysis_result: 分析结果对象
        event_start_date: 活动开始日期
        event_end_date: 活动结束日期
        save_dir: 保存目录（可选）
        
    返回:
        包含图表的字典
    """
    # 输入校验
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df必须是DataFrame，当前类型: {type(df)}")
    if analysis_result is None:
        raise ValueError("analysis_result不能为空")
    
    # 创建输出目录
    if save_dir:
        try:
            import os
            os.makedirs(save_dir, exist_ok=True)
        except Exception as e:
            warnings.warn(f"创建输出目录失败: {str(e)}")
    
    visualizer = SalesVisualizer()
    
    figures = {}
    
    # 趋势图
    trend_path = None
    if save_dir:
        trend_path = f"{save_dir}/trend_chart.png"
    
    try:
        figures['trend'] = visualizer.create_trend_chart(
            df, analysis_result, event_start_date, event_end_date,
            save_path=trend_path
        )
    except Exception as e:
        warnings.warn(f"创建趋势图失败: {str(e)}")
        figures['trend'] = None
    
    # 汇总图
    summary_path = None
    if save_dir:
        summary_path = f"{save_dir}/summary_chart.png"
    
    try:
        figures['summary'] = visualizer.create_summary_chart(
            analysis_result, save_path=summary_path
        )
    except Exception as e:
        warnings.warn(f"创建汇总图失败: {str(e)}")
        figures['summary'] = None
    
    return figures


if __name__ == '__main__':
    from generate_sales_data import SalesDataGenerator
    from event_study_analyzer import analyze_sales_data
    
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
    
    analysis_result, analyzer = analyze_sales_data(
        df,
        event_start_date=true_metrics['event_start_date'],
        event_end_date=true_metrics['event_end_date']
    )
    
    figures = visualize_analysis(
        df, analysis_result,
        event_start_date=true_metrics['event_start_date'],
        event_end_date=true_metrics['event_end_date'],
        save_dir='test_output'
    )
    
    print("\n可视化完成，请查看 test_output/ 目录")

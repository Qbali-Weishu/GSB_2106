import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib import rcParams
from typing import Optional, Tuple, Dict, Any
import warnings

# 设置全局样式参数
rcParams['font.family'] = ['Arial Unicode MS', 'SimHei', 'Microsoft YaHei', 'DejaVu Sans']
rcParams['font.size'] = 12
rcParams['axes.titlesize'] = 16
rcParams['axes.labelsize'] = 13
rcParams['xtick.labelsize'] = 11
rcParams['ytick.labelsize'] = 11
rcParams['legend.fontsize'] = 11
rcParams['figure.titlesize'] = 18
rcParams['axes.unicode_minus'] = False
rcParams['figure.dpi'] = 120
rcParams['figure.facecolor'] = 'white'
rcParams['axes.facecolor'] = '#f8f9fa'
rcParams['grid.color'] = '#e9ecef'
rcParams['grid.linestyle'] = '-'
rcParams['grid.linewidth'] = 0.8
rcParams['axes.spines.top'] = False
rcParams['axes.spines.right'] = False


class ProfessionalColorScheme:
    """专业配色方案"""
    
    # 主色调 - 基于 tableau 配色的专业版
    ACTUAL = '#2c3e50'        # 深蓝灰 - 实际值
    PREDICTED = '#3498db'     # 亮蓝 - 预测值
    LIFT = '#27ae60'          # 翠绿 - 增量（正效果）
    CANNIBALIZATION = '#e74c3c'  # 红色 - 透支（负效果）
    
    # 背景色
    PRE_EVENT_BG = '#ebf5fb'      # 极浅蓝
    EVENT_BG = '#fef9e7'          # 极浅黄
    POST_EVENT_BG = '#fdfefe'     # 近白
    
    # 强调色
    ACCENT = '#9b59b6'          # 紫色
    SUCCESS = '#27ae60'
    WARNING = '#f39c12'
    DANGER = '#e74c3c'
    
    # 中性色
    GRAY_100 = '#f8f9fa'
    GRAY_200 = '#e9ecef'
    GRAY_300 = '#dee2e6'
    GRAY_400 = '#ced4da'
    GRAY_500 = '#adb5bd'
    GRAY_600 = '#6c757d'
    GRAY_700 = '#495057'
    GRAY_800 = '#343a40'
    GRAY_900 = '#212529'


class SalesVisualizer:
    """
    专业级销售数据可视化器
    
    改进点：
    1. 字体大小适中且专业
    2. 图例位置合理，不覆盖数据
    3. 配色方案专业（tableau风格）
    4. 标题对齐，布局整洁
    """
    
    def __init__(self, figsize: Tuple[int, int] = (14, 8)):
        """
        初始化可视化器
        
        参数:
            figsize: 图表尺寸
        """
        if not isinstance(figsize, tuple) or len(figsize) != 2:
            raise ValueError(f"figsize必须是包含两个正整数的元组，当前值: {figsize}")
        if figsize[0] <= 0 or figsize[1] <= 0:
            raise ValueError(f"figsize的元素必须为正数，当前值: {figsize}")
            
        self.figsize = figsize
        self.colors = ProfessionalColorScheme()
        
    def _calculate_dynamic_offsets(self, 
                                    y_data: np.ndarray,
                                    direction: str = 'up') -> Tuple[float, float]:
        """
        动态计算标注的偏移量
        
        参数:
            y_data: Y轴数据
            direction: 'up' 表示在数据上方标注，'down' 表示在数据下方标注
            
        返回:
            (箭头位置偏移, 文字位置偏移) - 绝对偏移量
        """
        if len(y_data) == 0:
            return 0.0, 0.0
        
        y_min = np.min(y_data)
        y_max = np.max(y_data)
        y_range = y_max - y_min
        
        # 处理所有值相同的情况
        if y_range <= 1e-10:
            # 使用基于值的固定偏移
            base_offset = max(abs(y_max) * 0.05, 100.0)
            arrow_offset = base_offset * 0.3
            text_offset = base_offset
        else:
            # 基于数据范围的相对偏移
            # 箭头位置：数据范围的3%
            # 文字位置：数据范围的12%
            arrow_offset = y_range * 0.03
            text_offset = y_range * 0.12
        
        return arrow_offset, text_offset
    
    def _get_annotation_position(self,
                                   event_df: pd.DataFrame,
                                   value_col: str,
                                   direction: str = 'max') -> Tuple[Any, float]:
        """
        获取标注的最佳位置（数据点）
        
        参数:
            event_df: 期间数据DataFrame
            value_col: 值列名
            direction: 'max' 找最大值位置，'min' 找最小值位置
            
        返回:
            (日期, 值)
        """
        if len(event_df) == 0:
            return None, 0.0
        
        if direction == 'max':
            idx = event_df[value_col].idxmax()
        else:
            idx = event_df[value_col].idxmin()
        
        row = event_df.loc[idx]
        return row['date'], row[value_col]
    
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
        创建专业级趋势折线图
        
        改进点：
        1. 字体更大更清晰
        2. 图例放在底部，不覆盖数据
        3. 配色专业（深蓝/亮蓝/翠绿/红色）
        4. 标题居中，布局整洁
        """
        # 输入校验
        if not isinstance(df, pd.DataFrame):
            raise ValueError(f"df必须是DataFrame，当前类型: {type(df)}")
        
        required_cols = [date_col, sales_col]
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"列 '{col}' 不存在，可用列: {list(df.columns)}")
        
        if analysis_result is None:
            raise ValueError("analysis_result不能为空")
        
        # 准备数据
        df = df.copy()
        try:
            df[date_col] = pd.to_datetime(df[date_col])
        except Exception as e:
            raise ValueError(f"无法将列 '{date_col}' 转换为日期: {str(e)}")
        
        df = df.sort_values(date_col).reset_index(drop=True)
        
        dates = df[date_col].values
        actual_sales = df[sales_col].values
        predicted_sales = analysis_result.predicted_sales
        
        if len(dates) != len(predicted_sales):
            raise ValueError(f"数据长度不匹配：dates({len(dates)}) != predicted({len(predicted_sales)})")
        
        # 转换日期
        try:
            event_start = pd.to_datetime(event_start_date)
            event_end = pd.to_datetime(event_end_date)
        except Exception as e:
            raise ValueError(f"无法解析活动日期: {str(e)}")
        
        # 找到期间索引
        event_mask = (df[date_col] >= event_start) & (df[date_col] <= event_end)
        post_event_mask = df[date_col] > event_end
        
        event_indices = np.where(event_mask)[0]
        post_event_indices = np.where(post_event_mask)[0]
        
        # 创建图表
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # 绘制背景区域
        self._add_background_regions(ax, dates, event_start, event_end)
        
        # 绘制折线
        lines = []
        line_actual, = ax.plot(dates, actual_sales, 
                               color=self.colors.ACTUAL,
                               linewidth=3, solid_capstyle='round',
                               label='实际销售额', zorder=4)
        lines.append(line_actual)
        
        line_predicted, = ax.plot(dates, predicted_sales, 
                                  color=self.colors.PREDICTED,
                                  linewidth=2.5, linestyle='--', solid_capstyle='round',
                                  label='预测正常销售额', zorder=4)
        lines.append(line_predicted)
        
        # 填充区域
        fill_patches = []
        
        # 增量区域
        event_dates = dates[event_mask]
        event_actual = actual_sales[event_mask]
        event_predicted = predicted_sales[event_mask]
        lift_mask = event_actual > event_predicted
        
        if lift_mask.any():
            fill_lift = ax.fill_between(event_dates[lift_mask],
                                        event_predicted[lift_mask],
                                        event_actual[lift_mask],
                                        alpha=0.35, color=self.colors.LIFT, zorder=2)
            fill_patches.append(('促销增量区域', fill_lift))
        
        # 透支区域
        if len(post_event_indices) > 0:
            post_dates = dates[post_event_mask]
            post_actual = actual_sales[post_event_mask]
            post_predicted = predicted_sales[post_event_mask]
            cann_mask = post_actual < post_predicted
            
            if cann_mask.any():
                fill_cann = ax.fill_between(post_dates[cann_mask],
                                            post_actual[cann_mask],
                                            post_predicted[cann_mask],
                                            alpha=0.35, color=self.colors.CANNIBALIZATION, zorder=2)
                fill_patches.append(('消费透支区域', fill_cann))
        
        # 添加活动期间垂直线
        ax.axvline(x=event_start, color=self.colors.WARNING, 
                   linestyle='--', linewidth=2, alpha=0.8, zorder=3)
        ax.axvline(x=event_end, color=self.colors.WARNING, 
                   linestyle='--', linewidth=2, alpha=0.8, zorder=3)
        
        # 添加文字标注
        if show_annotations:
            self._add_annotations_pro(ax, analysis_result, 
                                      dates, actual_sales, predicted_sales,
                                      event_start, event_end, 
                                      event_mask, post_event_mask, df, date_col)
        
        # 设置图表样式
        self._style_chart_pro(ax, fig, event_start, event_end, analysis_result)
        
        # 创建图例（放在底部，不覆盖数据）
        self._create_legend_pro(ax, lines, fill_patches, event_start, event_end)
        
        # 保存
        if save_path:
            try:
                plt.savefig(save_path, dpi=150, bbox_inches='tight',
                           facecolor='white', edgecolor='none',
                           pad_inches=0.2)
                print(f"图表已保存到: {save_path}")
            except Exception as e:
                warnings.warn(f"保存图表失败: {str(e)}")
        
        return fig
    
    def _add_background_regions(self, ax, dates, event_start, event_end):
        """添加专业的背景区域"""
        # 活动前
        ax.axvspan(dates[0], event_start, alpha=0.6, 
                  color=self.colors.PRE_EVENT_BG, zorder=0)
        # 活动期间
        ax.axvspan(event_start, event_end, alpha=0.7, 
                  color=self.colors.EVENT_BG, zorder=0)
        # 活动后
        ax.axvspan(event_end, dates[-1], alpha=0.6, 
                  color=self.colors.POST_EVENT_BG, zorder=0)
    
    def _add_annotations_pro(self, ax, analysis_result,
                             dates, actual_sales, predicted_sales,
                             event_start, event_end,
                             event_mask, post_event_mask, df, date_col):
        """添加专业的文字标注"""
        # 获取所有数据用于计算偏移
        all_y = np.concatenate([actual_sales, predicted_sales])
        
        # 标注增量
        if analysis_result.total_lift > 0 and event_mask.any():
            # 计算偏差
            event_actual = actual_sales[event_mask]
            event_pred = predicted_sales[event_mask]
            event_deviation = event_actual - event_pred
            
            # 找增量最大的位置
            max_dev_idx_in_event = np.argmax(event_deviation)
            
            # 转换为全局索引
            event_indices = np.where(event_mask)[0]
            max_dev_idx = event_indices[max_dev_idx_in_event]
            
            annot_date = dates[max_dev_idx]
            annot_y = actual_sales[max_dev_idx]
            
            # 动态计算偏移
            arrow_offset, text_offset = self._calculate_dynamic_offsets(all_y, direction='up')
            
            # 标注文本
            lift_text = f"促销增量\n¥{analysis_result.total_lift:,.0f}"
            
            ax.annotate(lift_text,
                       xy=(annot_date, annot_y),
                       xytext=(annot_date, annot_y + text_offset),
                       ha='center', va='bottom',
                       fontsize=12, fontweight='bold',
                       color=self.colors.LIFT,
                       arrowprops=dict(arrowstyle='->', color=self.colors.LIFT, 
                                      lw=2, connectionstyle='arc3,rad=0.15'),
                       bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.95,
                                edgecolor=self.colors.LIFT, lw=1.5))
        
        # 标注透支
        if analysis_result.total_cannibalization > 0 and post_event_mask.any():
            # 计算偏差
            post_actual = actual_sales[post_event_mask]
            post_pred = predicted_sales[post_event_mask]
            post_deviation = post_pred - post_actual
            
            # 只考虑实际 < 预测的情况
            valid_mask = post_deviation > 0
            if valid_mask.any():
                # 找透支最大的位置
                max_dev_idx_in_post = np.argmax(post_deviation * valid_mask.astype(int))
                
                # 转换为全局索引
                post_indices = np.where(post_event_mask)[0]
                max_dev_idx = post_indices[max_dev_idx_in_post]
                
                annot_date = dates[max_dev_idx]
                annot_y = actual_sales[max_dev_idx]
                
                # 动态计算偏移
                arrow_offset, text_offset = self._calculate_dynamic_offsets(all_y, direction='down')
                
                # 标注文本
                cann_text = f"消费透支\n¥{analysis_result.total_cannibalization:,.0f}"
                
                ax.annotate(cann_text,
                           xy=(annot_date, annot_y),
                           xytext=(annot_date, annot_y - text_offset),
                           ha='center', va='top',
                           fontsize=12, fontweight='bold',
                           color=self.colors.CANNIBALIZATION,
                           arrowprops=dict(arrowstyle='->', color=self.colors.CANNIBALIZATION,
                                          lw=2, connectionstyle='arc3,rad=-0.15'),
                           bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.95,
                                    edgecolor=self.colors.CANNIBALIZATION, lw=1.5))
    
    def _style_chart_pro(self, ax, fig, event_start, event_end, analysis_result):
        """设置专业的图表样式"""
        # 主标题
        ax.set_title('促销活动效果分析 - 事件分析法',
                    fontsize=18, fontweight='bold', pad=25, color=self.colors.GRAY_800)
        
        # Y轴
        ax.set_ylabel('销售额 (¥)', fontsize=14, labelpad=15, color=self.colors.GRAY_700)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'¥{x:,.0f}'))
        
        # X轴
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        plt.xticks(rotation=45, ha='right')
        
        # 网格
        ax.grid(True, alpha=0.5, axis='y', zorder=1)
        ax.grid(False, axis='x')
        
        # 添加净增量信息框（左上角）
        if hasattr(analysis_result, 'confidence_interval'):
            ci = analysis_result.confidence_interval
            if ci and ci[0] is not None and not np.isnan(ci[0]):
                net_text = (f"净增量: ¥{analysis_result.net_lift:,.0f}\n"
                           f"95%置信区间:\n(¥{ci[0]:,.0f}, ¥{ci[1]:,.0f})")
            else:
                net_text = f"净增量: ¥{analysis_result.net_lift:,.0f}"
        else:
            net_text = f"净增量: ¥{analysis_result.net_lift:,.0f}"
        
        # 颜色
        net_color = self.colors.SUCCESS if analysis_result.net_lift > 0 else self.colors.DANGER
        net_symbol = "✓" if analysis_result.net_lift > 0 else "⚠"
        
        # 信息框
        bbox_props = dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.95,
                         edgecolor=net_color, lw=2)
        
        ax.text(0.025, 0.97, f"{net_symbol} {net_text}",
               transform=ax.transAxes, fontsize=12, fontweight='bold',
               verticalalignment='top', bbox=bbox_props, color=net_color,
               zorder=10)
        
        # 调整布局
        plt.tight_layout(rect=[0, 0.08, 1, 0.95])  # 留出底部空间给图例
    
    def _create_legend_pro(self, ax, lines, fill_patches, event_start, event_end):
        """创建专业的图例（放在底部，不覆盖数据）"""
        legend_elements = []
        
        # 折线
        legend_elements.append(Line2D([0], [0], color=self.colors.ACTUAL, 
                                      lw=3, label='实际销售额'))
        legend_elements.append(Line2D([0], [0], color=self.colors.PREDICTED, 
                                      lw=2.5, linestyle='--', label='预测正常销售额'))
        
        # 填充区域
        legend_elements.append(Patch(facecolor=self.colors.LIFT, alpha=0.35, 
                                     edgecolor='none', label='促销增量区域'))
        legend_elements.append(Patch(facecolor=self.colors.CANNIBALIZATION, alpha=0.35,
                                     edgecolor='none', label='消费透支区域'))
        
        # 期间
        legend_elements.append(Patch(facecolor=self.colors.EVENT_BG, alpha=0.7,
                                     edgecolor=self.colors.WARNING, lw=1.5,
                                     label='促销活动期间'))
        
        # 放在底部，多列布局
        ax.legend(handles=legend_elements,
                 loc='upper center',
                 bbox_to_anchor=(0.5, -0.12),
                 ncol=3,
                 fontsize=11,
                 frameon=True,
                 fancybox=True,
                 shadow=False,
                 borderpad=1,
                 labelspacing=0.8)
    
    def create_summary_chart(self,
                             analysis_result: Any,
                             save_path: Optional[str] = None) -> plt.Figure:
        """
        创建专业的汇总指标图表
        """
        if analysis_result is None:
            raise ValueError("analysis_result不能为空")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # ============ 第一个子图：指标对比 ============
        ax1 = axes[0]
        
        metrics = ['促销增量', '消费透支', '净增量']
        values = [
            analysis_result.total_lift,
            -analysis_result.total_cannibalization,
            analysis_result.net_lift
        ]
        
        colors = [
            self.colors.LIFT,
            self.colors.CANNIBALIZATION,
            self.colors.LIFT if analysis_result.net_lift > 0 else self.colors.CANNIBALIZATION
        ]
        
        bars = ax1.bar(metrics, values, color=colors, alpha=0.75,
                      edgecolor=self.colors.GRAY_700, linewidth=1.2, zorder=3)
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            
            # 格式化标签
            if height >= 0:
                val_text = f"¥{height:,.0f}"
                y_offset = 0.02 * max(abs(v) for v in values)
                va = 'bottom'
            else:
                val_text = f"-¥{abs(height):,.0f}"
                y_offset = -0.02 * max(abs(v) for v in values)
                va = 'top'
            
            ax1.annotate(val_text,
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, y_offset),
                        textcoords="offset points",
                        ha='center', va=va,
                        fontsize=12, fontweight='bold',
                        color=self.colors.GRAY_800)
        
        # 样式
        ax1.axhline(y=0, color=self.colors.GRAY_600, linewidth=1.2, zorder=2)
        ax1.set_title('关键指标对比', fontsize=15, fontweight='bold', pad=20, color=self.colors.GRAY_800)
        ax1.set_ylabel('金额 (¥)', fontsize=13, labelpad=12, color=self.colors.GRAY_700)
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'¥{x:,.0f}'))
        ax1.grid(axis='y', alpha=0.5, zorder=1)
        ax1.set_facecolor(self.colors.GRAY_100)
        
        # ============ 第二个子图：占比 ============
        ax2 = axes[1]
        
        total = analysis_result.total_lift + analysis_result.total_cannibalization
        
        if total > 0 and analysis_result.total_lift > 0 and analysis_result.total_cannibalization > 0:
            lift_pct = analysis_result.total_lift / total * 100
            cann_pct = analysis_result.total_cannibalization / total * 100
            
            labels = [f'促销增量\n{lift_pct:.1f}%',
                     f'消费透支\n{cann_pct:.1f}%']
            sizes = [analysis_result.total_lift, analysis_result.total_cannibalization]
            colors_pie = [self.colors.LIFT, self.colors.CANNIBALIZATION]
            
            # 环形图
            # pie 返回 (patches, texts, autotexts)，即使 autopct=''
            pie_result = ax2.pie(sizes, labels=labels, colors=colors_pie,
                                 autopct='', startangle=90,
                                 wedgeprops=dict(width=0.45, edgecolor='white', linewidth=2),
                                 textprops=dict(fontsize=12, fontweight='bold'))
            wedges = pie_result[0]
            texts = pie_result[1]
            
            # 中心文字
            ax2.text(0, 0, f'总影响\n¥{total:,.0f}',
                    ha='center', va='center',
                    fontsize=14, fontweight='bold', color=self.colors.GRAY_800)
            
            ax2.set_title('增量与透支占比', fontsize=15, fontweight='bold', pad=20, color=self.colors.GRAY_800)
        else:
            ax2.text(0.5, 0.5, '无有效对比数据\n(增量或透支为0)',
                    ha='center', va='center', fontsize=13, transform=ax2.transAxes,
                    color=self.colors.GRAY_600)
            ax2.set_title('增量与透支占比', fontsize=15, fontweight='bold', pad=20, color=self.colors.GRAY_800)
            ax2.set_facecolor(self.colors.GRAY_100)
        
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
            save_dir = None
    
    visualizer = SalesVisualizer()
    
    figures = {}
    
    # 趋势图
    trend_path = f"{save_dir}/trend_chart.png" if save_dir else None
    try:
        figures['trend'] = visualizer.create_trend_chart(
            df, analysis_result, event_start_date, event_end_date,
            save_path=trend_path
        )
    except Exception as e:
        warnings.warn(f"创建趋势图失败: {str(e)}")
        figures['trend'] = None
    
    # 汇总图
    summary_path = f"{save_dir}/summary_chart.png" if save_dir else None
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

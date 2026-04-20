import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib import rcParams
from typing import Optional, Tuple, Dict, Any
import warnings

CHINESE_FONTS = [
    'Hiragino Sans GB',
    'STHeiti',
    'PingFang HK',
    'Arial Unicode MS',
    'Heiti TC',
]

FONT_FALLBACK = ['DejaVu Sans', 'Arial', 'sans-serif']

ALL_FONTS = CHINESE_FONTS + FONT_FALLBACK

rcParams['font.family'] = ['sans-serif']
rcParams['font.sans-serif'] = ALL_FONTS
rcParams['font.size'] = 14
rcParams['axes.titlesize'] = 20
rcParams['axes.labelsize'] = 16
rcParams['xtick.labelsize'] = 13
rcParams['ytick.labelsize'] = 13
rcParams['legend.fontsize'] = 13
rcParams['figure.titlesize'] = 22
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
    ACTUAL = '#1a365d'
    PREDICTED = '#3182ce'
    LIFT = '#38a169'
    CANNIBALIZATION = '#e53e3e'
    
    PRE_EVENT_BG = '#ebf8ff'
    EVENT_BG = '#fffbeb'
    POST_EVENT_BG = '#ffffff'
    
    SUCCESS = '#38a169'
    WARNING = '#d69e2e'
    DANGER = '#e53e3e'
    
    GRAY_100 = '#f7fafc'
    GRAY_200 = '#edf2f7'
    GRAY_300 = '#e2e8f0'
    GRAY_400 = '#cbd5e0'
    GRAY_500 = '#a0aec0'
    GRAY_600 = '#718096'
    GRAY_700 = '#4a5568'
    GRAY_800 = '#2d3748'
    GRAY_900 = '#1a202c'


class SalesVisualizerV2:
    """
    改进版可视化器：
    1. 消除白边
    2. 平滑折线（插值加密）
    3. 系统中文字体
    4. 专业配色
    """
    
    def __init__(self, figsize: Tuple[int, int] = (16, 9)):
        self.figsize = figsize
        self.colors = ProfessionalColorScheme()
        self._setup_fonts()
    
    def _setup_fonts(self):
        """尝试设置中文字体"""
        import matplotlib.font_manager as fm
        import os
        
        chinese_keywords = ['hiragino', 'stheiti', 'pingfang', 'arial unicode', 'heiti', 'simhei']
        
        available = []
        for font_path in fm.findSystemFonts():
            font_name = os.path.basename(font_path).lower()
            for kw in chinese_keywords:
                if kw in font_name:
                    try:
                        font = fm.FontProperties(fname=font_path)
                        name = font.get_name()
                        if name not in available:
                            available.append(name)
                        break
                    except:
                        pass
        
        if available:
            rcParams['font.sans-serif'] = available + ['DejaVu Sans', 'Arial']
            rcParams['font.family'] = ['sans-serif']
    
    def _smooth_line(self, x: np.ndarray, y: np.ndarray, n_points: int = 200) -> Tuple[np.ndarray, np.ndarray]:
        """
        使用三次样条插值平滑折线
        
        参数:
            x: 原始x值（日期转换为浮点数）
            y: 原始y值
            n_points: 插值后的点数
        
        返回:
            (平滑后的x, 平滑后的y)
        """
        from scipy.interpolate import make_interp_spline
        
        if len(x) < 4:
            return x, y
        
        try:
            x = np.asarray(x, dtype=np.float64)
            y = np.asarray(y, dtype=np.float64)
            
            sort_idx = np.argsort(x)
            x_sorted = x[sort_idx]
            y_sorted = y[sort_idx]
            
            k = min(3, len(x_sorted) - 1)
            spl = make_interp_spline(x_sorted, y_sorted, k=k)
            
            x_new = np.linspace(x_sorted.min(), x_sorted.max(), n_points)
            y_new = spl(x_new)
            
            return x_new, y_new
            
        except Exception as e:
            warnings.warn(f"插值失败，使用原始数据: {str(e)}")
            return x, y
    
    def create_trend_chart(self,
                           df: pd.DataFrame,
                           analysis_result: Any,
                           event_start_date: str,
                           event_end_date: str,
                           date_col: str = 'date',
                           sales_col: str = 'actual_sales',
                           smooth: bool = False,
                           min_points_for_smooth: int = 10,
                           show_annotations: bool = True,
                           save_path: Optional[str] = None) -> plt.Figure:
        """
        创建趋势折线图（改进版）
        """
        if not isinstance(df, pd.DataFrame):
            raise ValueError(f"df必须是DataFrame，当前类型: {type(df)}")
        
        if date_col not in df.columns or sales_col not in df.columns:
            raise ValueError(f"列不存在，可用列: {list(df.columns)}")
        
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).reset_index(drop=True)
        
        dates = df[date_col].values
        actual_sales = df[sales_col].values
        predicted_sales = analysis_result.predicted_sales
        
        if len(dates) != len(predicted_sales):
            raise ValueError(f"数据长度不匹配：dates({len(dates)}) != predicted({len(predicted_sales)})")
        
        event_start = pd.to_datetime(event_start_date)
        event_end = pd.to_datetime(event_end_date)
        
        event_mask = (df[date_col] >= event_start) & (df[date_col] <= event_end)
        post_event_mask = df[date_col] > event_end
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        fig.subplots_adjust(left=0.08, right=0.97, top=0.92, bottom=0.18)
        
        self._add_background_regions(ax, dates, event_start, event_end)
        
        dates_num = mdates.date2num(dates)
        
        n_points = len(dates)
        
        if smooth and n_points >= min_points_for_smooth:
            n_smooth = max(200, n_points * 5)
            dates_smooth_actual, actual_smooth = self._smooth_line(dates_num, actual_sales, n_smooth)
            dates_smooth_pred, pred_smooth = self._smooth_line(dates_num, predicted_sales, n_smooth)
            
            line_actual, = ax.plot(mdates.num2date(dates_smooth_actual), actual_smooth,
                                   color=self.colors.ACTUAL,
                                   linewidth=3.5, solid_capstyle='round',
                                   label='实际销售额', zorder=4, alpha=0.95)
            
            line_predicted, = ax.plot(mdates.num2date(dates_smooth_pred), pred_smooth,
                                      color=self.colors.PREDICTED,
                                      linewidth=3, linestyle='--', solid_capstyle='round',
                                      label='预测正常销售额', zorder=4, alpha=0.9)
        else:
            if smooth and n_points < min_points_for_smooth:
                warnings.warn(f"数据点较少 ({n_points} 个)，跳过平滑插值以避免鬼畜波浪线")
            
            line_actual, = ax.plot(dates, actual_sales,
                                   color=self.colors.ACTUAL,
                                   linewidth=3.5, solid_capstyle='round',
                                   label='实际销售额', zorder=4,
                                   marker='o', markersize=4, alpha=0.8)
            
            line_predicted, = ax.plot(dates, predicted_sales,
                                      color=self.colors.PREDICTED,
                                      linewidth=3, linestyle='--', solid_capstyle='round',
                                      label='预测正常销售额', zorder=4,
                                      marker='s', markersize=3, alpha=0.7)
        
        event_dates = dates[event_mask]
        event_actual = actual_sales[event_mask]
        event_predicted = predicted_sales[event_mask]
        lift_mask = event_actual > event_predicted
        
        if lift_mask.any():
            ax.fill_between(event_dates[lift_mask],
                           event_predicted[lift_mask],
                           event_actual[lift_mask],
                           alpha=0.4, color=self.colors.LIFT, zorder=2)
        
        if post_event_mask.any():
            post_dates = dates[post_event_mask]
            post_actual = actual_sales[post_event_mask]
            post_predicted = predicted_sales[post_event_mask]
            cann_mask = post_actual < post_predicted
            
            if cann_mask.any():
                ax.fill_between(post_dates[cann_mask],
                               post_actual[cann_mask],
                               post_predicted[cann_mask],
                               alpha=0.4, color=self.colors.CANNIBALIZATION, zorder=2)
        
        ax.axvline(x=event_start, color=self.colors.WARNING,
                   linestyle='--', linewidth=2.5, alpha=0.9, zorder=3)
        ax.axvline(x=event_end, color=self.colors.WARNING,
                   linestyle='--', linewidth=2.5, alpha=0.9, zorder=3)
        
        if show_annotations:
            self._add_annotations(ax, analysis_result,
                                  dates, actual_sales, predicted_sales,
                                  event_start, event_end,
                                  event_mask, post_event_mask)
        
        self._style_chart(ax, analysis_result, event_start, event_end)
        self._create_legend(ax)
        
        if save_path:
            try:
                plt.savefig(save_path, dpi=150,
                           facecolor='white', edgecolor='none',
                           bbox_inches='tight', pad_inches=0.1)
                print(f"图表已保存到: {save_path}")
            except Exception as e:
                warnings.warn(f"保存图表失败: {str(e)}")
        
        return fig
    
    def _add_background_regions(self, ax, dates, event_start, event_end):
        ax.axvspan(dates[0], event_start, alpha=0.5,
                  color=self.colors.PRE_EVENT_BG, zorder=0)
        ax.axvspan(event_start, event_end, alpha=0.6,
                  color=self.colors.EVENT_BG, zorder=0)
        ax.axvspan(event_end, dates[-1], alpha=0.3,
                  color=self.colors.POST_EVENT_BG, zorder=0)
    
    def _add_annotations(self, ax, analysis_result,
                         dates, actual_sales, predicted_sales,
                         event_start, event_end,
                         event_mask, post_event_mask):
        all_y = np.concatenate([actual_sales, predicted_sales])
        y_min = all_y.min()
        y_max = all_y.max()
        y_range = y_max - y_min
        
        if y_range <= 1e-10:
            y_range = max(abs(y_max) * 0.1, 1000)
        
        arrow_offset = y_range * 0.04
        text_offset = y_range * 0.15
        
        if analysis_result.total_lift > 0 and event_mask.any():
            event_actual = actual_sales[event_mask]
            event_pred = predicted_sales[event_mask]
            event_deviation = event_actual - event_pred
            
            max_dev_idx_in_event = np.argmax(event_deviation)
            event_indices = np.where(event_mask)[0]
            max_dev_idx = event_indices[max_dev_idx_in_event]
            
            annot_date = dates[max_dev_idx]
            annot_y = actual_sales[max_dev_idx]
            
            lift_text = f"促销增量\n¥{analysis_result.total_lift:,.0f}"
            
            ax.annotate(lift_text,
                       xy=(annot_date, annot_y),
                       xytext=(annot_date, annot_y + text_offset),
                       ha='center', va='bottom',
                       fontsize=13, fontweight='bold',
                       color=self.colors.LIFT,
                       arrowprops=dict(arrowstyle='->', color=self.colors.LIFT,
                                      lw=2, connectionstyle='arc3,rad=0.15'),
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.95,
                                edgecolor=self.colors.LIFT, lw=1.5))
        
        if analysis_result.total_cannibalization > 0 and post_event_mask.any():
            post_actual = actual_sales[post_event_mask]
            post_pred = predicted_sales[post_event_mask]
            post_deviation = post_pred - post_actual
            
            valid_mask = post_deviation > 0
            if valid_mask.any():
                max_dev_idx_in_post = np.argmax(post_deviation * valid_mask.astype(int))
                post_indices = np.where(post_event_mask)[0]
                max_dev_idx = post_indices[max_dev_idx_in_post]
                
                annot_date = dates[max_dev_idx]
                annot_y = actual_sales[max_dev_idx]
                
                cann_text = f"消费透支\n¥{analysis_result.total_cannibalization:,.0f}"
                
                ax.annotate(cann_text,
                           xy=(annot_date, annot_y),
                           xytext=(annot_date, annot_y - text_offset),
                           ha='center', va='top',
                           fontsize=13, fontweight='bold',
                           color=self.colors.CANNIBALIZATION,
                           arrowprops=dict(arrowstyle='->', color=self.colors.CANNIBALIZATION,
                                          lw=2, connectionstyle='arc3,rad=-0.15'),
                           bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.95,
                                    edgecolor=self.colors.CANNIBALIZATION, lw=1.5))
    
    def _style_chart(self, ax, analysis_result, event_start, event_end):
        ax.set_title('促销活动效果分析 - 事件分析法',
                    fontsize=20, fontweight='bold', pad=25, color=self.colors.GRAY_800)
        
        ax.set_ylabel('销售额 (¥)', fontsize=16, labelpad=18, color=self.colors.GRAY_700)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'¥{x:,.0f}'))
        
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=13)
        
        ax.grid(True, alpha=0.6, axis='y', zorder=1)
        ax.grid(False, axis='x')
        
        ci_text = ""
        if hasattr(analysis_result, 'confidence_interval'):
            ci = analysis_result.confidence_interval
            if ci and ci[0] is not None and not np.isnan(ci[0]):
                if abs(ci[0] - ci[1]) > 1:
                    ci_text = f"\n95%置信区间:\n(¥{ci[0]:,.0f}, ¥{ci[1]:,.0f})"
        
        net_text = f"净增量: ¥{analysis_result.net_lift:,.0f}{ci_text}"
        
        net_color = self.colors.SUCCESS if analysis_result.net_lift > 0 else self.colors.DANGER
        net_symbol = ">" if analysis_result.net_lift > 0 else "!"
        
        bbox_props = dict(boxstyle='round,pad=0.6', facecolor='white', alpha=0.95,
                         edgecolor=net_color, lw=2)
        
        ax.text(0.02, 0.97, f"{net_symbol} {net_text}",
               transform=ax.transAxes, fontsize=14, fontweight='bold',
               verticalalignment='top', bbox=bbox_props, color=net_color,
               zorder=10)
    
    def _create_legend(self, ax):
        legend_elements = [
            Line2D([0], [0], color=self.colors.ACTUAL, lw=4, label='实际销售额'),
            Line2D([0], [0], color=self.colors.PREDICTED, lw=3, linestyle='--', label='预测正常销售额'),
            Patch(facecolor=self.colors.LIFT, alpha=0.4, edgecolor='none', label='促销增量区域'),
            Patch(facecolor=self.colors.CANNIBALIZATION, alpha=0.4, edgecolor='none', label='消费透支区域'),
            Patch(facecolor=self.colors.EVENT_BG, alpha=0.6, edgecolor=self.colors.WARNING, lw=2,
                 label='促销活动期间'),
        ]
        
        ax.legend(handles=legend_elements,
                 loc='upper center',
                 bbox_to_anchor=(0.5, -0.18),
                 ncol=3,
                 fontsize=13,
                 frameon=True,
                 fancybox=True,
                 shadow=False,
                 borderpad=1.2,
                 labelspacing=1,
                 columnspacing=2)


def visualize_analysis_v2(df: pd.DataFrame,
                          analysis_result: Any,
                          event_start_date: str,
                          event_end_date: str,
                          save_dir: Optional[str] = None,
                          smooth: bool = False,
                          min_points_for_smooth: int = 10) -> Dict[str, plt.Figure]:
    """
    便捷函数：执行可视化
    
    参数:
        smooth: 是否启用平滑插值（默认False，数据点少时可能产生鬼畜波浪线）
        min_points_for_smooth: 启用平滑插值的最少数据点（默认10个）
    """
    import os
    
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    
    visualizer = SalesVisualizerV2()
    
    figures = {}
    
    trend_path = os.path.join(save_dir, 'trend_chart.png') if save_dir else None
    fig_trend = visualizer.create_trend_chart(
        df, analysis_result,
        event_start_date, event_end_date,
        smooth=smooth,
        min_points_for_smooth=min_points_for_smooth,
        save_path=trend_path
    )
    figures['trend'] = fig_trend
    
    return figures


if __name__ == '__main__':
    from generate_sales_data import SalesDataGenerator
    from event_study_analyzer_v2 import analyze_sales_data_v2
    
    print("测试可视化模块...")
    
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
    
    print(f"\n真实指标：")
    print(f"  促销增量: ¥{true_metrics['total_lift']:,.0f}")
    print(f"  消费透支: ¥{true_metrics['total_cannibalization']:,.0f}")
    print(f"  净增量: ¥{true_metrics['net_lift']:,.0f}")
    
    analysis_result, analyzer = analyze_sales_data_v2(
        df,
        event_start_date=true_metrics['event_start_date'],
        event_end_date=true_metrics['event_end_date']
    )
    
    print(f"\n分析结果：")
    print(f"  促销增量: ¥{analysis_result.total_lift:,.0f}")
    print(f"  消费透支: ¥{analysis_result.total_cannibalization:,.0f}")
    print(f"  净增量: ¥{analysis_result.net_lift:,.0f}")
    
    print(f"\n生成图表...")
    figures = visualize_analysis_v2(
        df, analysis_result,
        true_metrics['event_start_date'],
        true_metrics['event_end_date'],
        save_dir='test_output_v2'
    )
    
    print("\n✓ 测试完成！")

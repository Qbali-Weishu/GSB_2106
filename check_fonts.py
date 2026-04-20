import matplotlib.font_manager as fm
import os
from matplotlib import rcParams

fonts = fm.findSystemFonts()

chinese_keywords = ['simhei', 'simsun', 'msyh', 'pingfang', 'stheiti', 'hiragino', 'arial unicode', 'noto sans cjk']

chinese_fonts = []
for font_path in fonts:
    font_name = os.path.basename(font_path).lower()
    for kw in chinese_keywords:
        if kw in font_name:
            try:
                font = fm.FontProperties(fname=font_path)
                chinese_fonts.append((font_path, font.get_name()))
                break
            except:
                pass

chinese_fonts = list(set(chinese_fonts))

print('='*60)
print('系统中可用的中文字体：')
print('='*60)
for font_path, font_name in chinese_fonts:
    print(f'{font_name}')
    print(f'  路径: {font_path}')
    print()

print('='*60)
print('matplotlib 当前字体设置：')
print('='*60)
print(f'font.family: {rcParams.get("font.family", "default")}')
print(f'font.sans-serif: {rcParams.get("font.sans-serif", "default")}')

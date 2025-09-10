import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.ticker as ticker
def assign_years(total_days, start_year, years):
    days_per_year = total_days // years
    remainder = total_days % years
    years_list = []
    for y in range(years):
        count = days_per_year + (1 if y < remainder else 0)
        years_list.extend([start_year + y] * count)
    return np.array(years_list)
# 读取数据
file_path1 = '/home/gis/lxh/Model/Adam27/ERA5_365_1982_2024.csv'
file_path2 = '/home/gis/lxh/Model/Adam27/ERA5_inputs3_batch0-9(1982-1992)_units-q_1982_2024.csv'
file_path3 = '/home/gis/lxh/Model/Adam27/ERA5_inputs3_batch10-19(1992-2002)_units-q_1982_2024.csv'
file_path4 = '/home/gis/lxh/Model/Adam27/ERA5_inputs3_batch20-29(2002-2012)_units-q_1982_2024.csv'
file_path5 = '/home/gis/lxh/Model/Adam27/ERA5_inputs3_batch30-39(2012-2022)_units-q_1982_2024.csv'

data1 = pd.read_csv(file_path1)
data2 = pd.read_csv(file_path2)
data3 = pd.read_csv(file_path3)
data4 = pd.read_csv(file_path4)
data5 = pd.read_csv(file_path5)


# 假设数据长度和年份对应关系
total_days1 = len(data1)
total_days2 = len(data2)
total_days3 = len(data3)
total_days4 = len(data4)
total_days5 = len(data5)

start_year1 = 1982
start_year2 = 1982
start_year3 = 1982
start_year4 = 1982
start_year5 = 1982

years1 = 43  # 1982 + 43 = 2024
years2 = 43  # 1982 + 43 = 2024
years3 = 43  # 1982 + 43 = 2024
years4 = 43 # 1982 + 43 = 2024
years5 = 43 # 1982 + 43 = 2024

# 赋年份
data1['year'] = assign_years(total_days1, start_year1, years1)
data2['year'] = assign_years(total_days2, start_year2, years2)
data3['year'] = assign_years(total_days3, start_year3, years3)
data4['year'] = assign_years(total_days4, start_year4, years4)
data5['year'] = assign_years(total_days5, start_year5, years5)



yearly_avg1 = data1.groupby('year')['prediction'].mean()
yearly_avg2 = data2.groupby('year')['prediction'].mean()
yearly_avg3 = data3.groupby('year')['prediction'].mean()
yearly_avg4 = data4.groupby('year')['prediction'].mean()
yearly_avg5 = data5.groupby('year')['prediction'].mean()




# 20
yearly_mean1 = data1.groupby('year')['prediction'].mean()
yearly_mean2 = data2.groupby('year')['prediction'].mean()
yearly_mean3 = data3.groupby('year')['prediction'].mean()
yearly_mean4 = data4.groupby('year')['prediction'].mean()
yearly_mean5 = data5.groupby('year')['prediction'].mean()


import numpy as np
def calculate_trend(yearly_series):
    """计算时间序列的线性趋势（斜率）"""
    years = yearly_series.index.values  # 自变量 x（年份）
    values = yearly_series.values       # 因变量 y（年度均值）
    # 线性回归：y = slope * x + intercept，返回 (slope, intercept)
    slope, intercept = np.polyfit(years, values, deg=1)
    return slope
# 分别计算每个序列的趋势
trend1 = calculate_trend(yearly_mean1)
trend2 = calculate_trend(-yearly_mean2+yearly_mean1)
trend3 = calculate_trend(-yearly_mean3+yearly_mean1)
trend4 = calculate_trend(-yearly_mean4+yearly_mean1)
trend5 = calculate_trend(-yearly_mean5+yearly_mean1)
# 打印结果
print("各序列的年际趋势（单位：因变量单位/年）：")
print(f"yearly_mean1 趋势: {trend1:.6f}")
print(f"yearly_mean2 趋势: {trend2:.6f}")
print(f"yearly_mean3 趋势: {trend3:.6f}")
print(f"yearly_mean4 趋势: {trend4:.6f}")
print(f"yearly_mean5 趋势: {trend5:.6f}")


# from matplotlib.patches import Rectangle  # 用于绘制色块
# import matplotlib.pyplot as plt
# import numpy as np
# # 设置中文显示
# plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
# plt.rcParams["axes.unicode_minus"] = False
# # 趋势数据和标签
# trends = [ trend2, trend3, trend4]
# labels = [
#     # "DD_PI_ASTD",
#     "DD_PI_ASTD_NQ",
#     "DD_PI_ASTD_NU",
#     "DD_PI_ASTD_NV"
#     # "VL"
# ]
# colors = [ '#ff7f0e', '#2ca02c', '#d62728']  # 与柱子颜色对应
# # 创建图表
# fig, ax = plt.subplots(figsize=(5, 9))
# # 调整柱宽和间距
# bar_width = 0.3
# spacing = 0.6
# x_pos = np.arange(len(trends)) * spacing
# bars = ax.bar(x_pos, trends, width=bar_width, color=colors)
# # 标题和坐标轴标签
# ax.set_title('2012-2022', fontsize=15, pad=20)
# ax.set_xlabel('Scenario Mode', fontsize=15, labelpad=10)
# ax.set_ylabel('Trend Difference (℃/year)', fontsize=15, labelpad=10)
# ax.set_xticks(x_pos)
# ax.set_xticklabels(labels, rotation=30,fontsize=12, ha='right')
# ax.yaxis.grid(True, linestyle='--', alpha=0.7)
# # -------------------------- 右上角色块+文本标签 --------------------------
# # 标签标题
#
# # 色块+文本标签（循环添加每个类别）
# label_offset = 0.05  # 每行标签的垂直偏移量（根据标签数量调整）
# for i, (label, color) in enumerate(zip(labels, colors)):
#     # 绘制色块（小矩形）
#     ax.add_patch(Rectangle(
#         xy=(0.7 - 0.3, 0.92 - i*label_offset),  # 色块位置（轴坐标系）
#         width=0.15, height=0.03,  # 色块大小（宽、高）
#         color=color,
#         transform=ax.transAxes,
#         clip_on=False  # 允许色块超出轴范围
#     ))
#     # 绘制文本标签
#     ax.text(
#         x=0.7 - 0.1, y=0.92 - i*label_offset + 0.012,  # 文本位置（与色块对齐）
#         s=label,
#         transform=ax.transAxes,
#         ha='left', va='center',  # 文本左对齐，垂直居中
#         fontsize=12
#     )
# # ----------------------------------------------------------------------
# plt.tight_layout()
# plt.savefig('/home/gis/lxh/结果图/FigS12d.png', dpi=300)
# plt.show()
#
# # plt.savefig('trend_comparison.png', dpi=300, bbox_inches='tight')  # 如需保存图片
#
# '''
# 标准化之后进行可视化
# '''

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import matplotlib.pyplot as plt
# 假设 data1 和 data3 中有 'year' 和 'prediction_std' 列
# 将 data1 和 data3 按年份分组，生成字典 {year: array_of_values}

# plt.figure(figsize=(12, 6))
plt.figure(figsize=(12, 6))
# 画ERA5每日点，颜色为半透明蓝色，x坐标左移0.15
# 修改颜色的方法是直接更改color_era5变量的RGBA值
# 例如，将颜色改为半透明红色：

# 或者使用十六进制颜色并转换为RGBA，例如浅蓝色：
y1 =-0.333278
y2 = 0.041487
# 原始颜色和浅色alpha
base_alpha = 0.1
light_alpha = 0.03  # 更浅的透明度
# 颜色基础
# 也可以叠加之前的年均值曲线，示例：
num_lines = 4  # 共4条线
cmap = plt.cm.Oranges  # 选择蓝色系渐变（可选：Greens, Oranges, Purples等）
colors = cmap(np.linspace(0.3, 0.9, num_lines))  # 从浅（0.3）到深（0.9）采样颜色

plt.plot(yearly_avg1.index, yearly_avg2-yearly_avg1.values, label='1982-1992', color=colors[0], markersize=0, linewidth=2,marker='o')
plt.plot(yearly_avg2.index, yearly_avg3-yearly_avg1.values, label='1992-2002', color=colors[1], markersize=0, linewidth=2,marker='o')
plt.plot(yearly_avg3.index, yearly_avg4-yearly_avg1.values, label='2002-2012', color=colors[2],markersize=0, linewidth=1.5 , marker='o')
plt.plot(yearly_avg4.index, yearly_avg5-yearly_avg1.values, label='2012-2022', color=colors[3], markersize=0, linewidth=1.5,marker='o')
# 绘制GIMMS数据
# plt.plot(yearly_avg_gimms.index, yearly_avg_gimms.values, label='GIMMS', color='black', markersize=0, linewidth=1.5,marker='o')

# plt.plot(yearly_avg1.index, yearly_avg1.values, label='ERA5 Yearly Mean', color='blue', marker='o')
# plt.plot(yearly_avg3.index, yearly_avg3.values, label='MERRA Yearly Mean', color='orange', marker='o')
plt.xlabel('Year', fontsize=20)
plt.ylabel('ASTD', fontsize=20)
# plt.axhline(y=-0.333278, color='black', linestyle='--', linewidth=2)
# plt.axhline(y=0.041487, color='black', linestyle='--', linewidth=2)
# plt.title('Daily and Yearly Mean Standardized Predictions for ERA5 and MERRA')
plt.legend()
plt.grid(True)
plt.rcParams.update({'font.size': 14})
plt.xticks(range(1981, 2025), fontsize=14)
plt.yticks(fontsize=14)
plt.xlim(1981.5, 2024.5)
plt.ylim(-0.04, 0.06)
# 设置x轴主刻度间隔为5年
plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(5))
# 设置y轴主刻度间隔为0.05
plt.gca().yaxis.set_major_locator(ticker.MultipleLocator(0.02))
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(loc='upper left', ncol=7)
plt.savefig('/home/gis/lxh/结果图/FigS13a.png', dpi=300)
plt.show()

# import numpy as np
# import matplotlib.pyplot as plt
# import matplotlib.colors as mcolors
# import numpy as np
# import matplotlib.pyplot as plt
# # 假设 data1 和 data3 中有 'year' 和 'prediction_std' 列
# # 将 data1 和 data3 按年份分组，生成字典 {year: array_of_values}
#
# # plt.figure(figsize=(12, 6))
# plt.figure(figsize=(12, 6))
# # 画ERA5每日点，颜色为半透明蓝色，x坐标左移0.15
# # 修改颜色的方法是直接更改color_era5变量的RGBA值
# # 例如，将颜色改为半透明红色：
#
# # 或者使用十六进制颜色并转换为RGBA，例如浅蓝色：
# y1 =-0.333278
# y2 = 0.041487
# # 原始颜色和浅色alpha
# base_alpha = 0.1
# light_alpha = 0.03  # 更浅的透明度
# # 颜色基础
# # 也可以叠加之前的年均值曲线，示例：
#
# plt.plot(yearly_avg1.index, -yearly_avg1.values, label='DD_PI_ASTD', color='black', markersize=0, linewidth=2,marker='o')
# plt.plot(yearly_avg2.index, -yearly_avg3.values, label='DD_PI_ASTD_NU', color='#2ca02c', markersize=0, linewidth=2,marker='o')
# # plt.plot(yearly_avg3.index, yearly_avg3.values, label='JRA55', color='orange',markersize=0, linewidth=1.5 , marker='o')
# # plt.plot(yearly_avg4.index, yearly_avg4.values, label='GLDAS', color='purple', markersize=0, linewidth=1.5,marker='o')
# # 绘制GIMMS数据
# # plt.plot(yearly_avg_gimms.index, yearly_avg_gimms.values, label='GIMMS', color='black', markersize=0, linewidth=1.5,marker='o')
#
# # plt.plot(yearly_avg1.index, yearly_avg1.values, label='ERA5 Yearly Mean', color='blue', marker='o')
# # plt.plot(yearly_avg3.index, yearly_avg3.values, label='MERRA Yearly Mean', color='orange', marker='o')
# plt.xlabel('Year', fontsize=20)
# plt.ylabel('ASTD', fontsize=20)
# plt.axhline(y=-0.333278, color='black', linestyle='--', linewidth=2)
# plt.axhline(y=0.041487, color='black', linestyle='--', linewidth=2)
# # plt.title('Daily and Yearly Mean Standardized Predictions for ERA5 and MERRA')
# plt.legend()
# plt.grid(True)
# plt.rcParams.update({'font.size': 14})
# plt.xticks(range(1981, 2025), fontsize=14)
# plt.yticks(fontsize=14)
# plt.xlim(1981.5, 2024.5)
# plt.ylim(0.9, 1)
# # 设置x轴主刻度间隔为5年
# plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(5))
# # 设置y轴主刻度间隔为0.05
# plt.gca().yaxis.set_major_locator(ticker.MultipleLocator(0.02))
# plt.grid(True, linestyle='--', alpha=0.5)
# plt.legend(loc='upper left', ncol=7)
# plt.savefig('/home/gis/lxh/结果图/FigS12b.png', dpi=300)
# plt.show()
#
# import numpy as np
# import matplotlib.pyplot as plt
# import matplotlib.colors as mcolors
# import numpy as np
# import matplotlib.pyplot as plt
# # 假设 data1 和 data3 中有 'year' 和 'prediction_std' 列
# # 将 data1 和 data3 按年份分组，生成字典 {year: array_of_values}
#
# # plt.figure(figsize=(12, 6))
# plt.figure(figsize=(12, 6))
# # 画ERA5每日点，颜色为半透明蓝色，x坐标左移0.15
# # 修改颜色的方法是直接更改color_era5变量的RGBA值
# # 例如，将颜色改为半透明红色：
#
# # 或者使用十六进制颜色并转换为RGBA，例如浅蓝色：
# y1 =-0.333278
# y2 = 0.041487
# # 原始颜色和浅色alpha
# base_alpha = 0.1
# light_alpha = 0.03  # 更浅的透明度
# # 颜色基础
# # 也可以叠加之前的年均值曲线，示例：
#
# plt.plot(yearly_avg1.index, -yearly_avg1.values, label='DD_PI_ASTD', color='black', markersize=0, linewidth=2,marker='o')
# plt.plot(yearly_avg2.index, -yearly_avg4.values, label='DD_PI_ASTD_NV', color='#d62728', markersize=0, linewidth=2,marker='o')
# # plt.plot(yearly_avg3.index, yearly_avg3.values, label='JRA55', color='orange',markersize=0, linewidth=1.5 , marker='o')
# # plt.plot(yearly_avg4.index, yearly_avg4.values, label='GLDAS', color='purple', markersize=0, linewidth=1.5,marker='o')
# # 绘制GIMMS数据
# # plt.plot(yearly_avg_gimms.index, yearly_avg_gimms.values, label='GIMMS', color='black', markersize=0, linewidth=1.5,marker='o')
#
# # plt.plot(yearly_avg1.index, yearly_avg1.values, label='ERA5 Yearly Mean', color='blue', marker='o')
# # plt.plot(yearly_avg3.index, yearly_avg3.values, label='MERRA Yearly Mean', color='orange', marker='o')
# plt.xlabel('Year', fontsize=20)
# plt.ylabel('ASTD', fontsize=20)
# plt.axhline(y=-0.333278, color='black', linestyle='--', linewidth=2)
# plt.axhline(y=0.041487, color='black', linestyle='--', linewidth=2)
# # plt.title('Daily and Yearly Mean Standardized Predictions for ERA5 and MERRA')
# plt.legend()
# plt.grid(True)
# plt.rcParams.update({'font.size': 14})
# plt.xticks(range(1981, 2025), fontsize=14)
# plt.yticks(fontsize=14)
# plt.xlim(1981.5, 2024.5)
# plt.ylim(0.9, 1)
# # 设置x轴主刻度间隔为5年
# plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(5))
# # 设置y轴主刻度间隔为0.05
# plt.gca().yaxis.set_major_locator(ticker.MultipleLocator(0.02))
# plt.grid(True, linestyle='--', alpha=0.5)
# plt.legend(loc='upper left', ncol=7)
# plt.savefig('/home/gis/lxh/结果图/FigS12c.png', dpi=300)
# plt.show()





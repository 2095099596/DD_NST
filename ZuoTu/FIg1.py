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
file_path3 = '/home/gis/lxh/Model/Adam27/ERA5_inputs3_batch30-39(2012-2022)_units-q_1982_2024.csv'
file_path4 = '/home/gis/lxh/Model/Adam26/TAI_GLDAS_365.csv'

data1 = pd.read_csv(file_path1)
data2 = pd.read_csv(file_path2)
data3 = pd.read_csv(file_path3)
data4 = pd.read_csv(file_path4)


# 假设数据长度和年份对应关系
total_days1 = len(data1)
total_days2 = len(data2)
total_days3 = len(data3)
total_days4 = len(data4)

start_year1 = 1982
start_year2 = 1982
start_year3 = 1982
start_year4 = 1985

years1 = 43  # 1982 + 43 = 2024
years2 = 43  # 1982 + 43 = 2024
years3 = 43  # 1982 + 43 = 2024
years4 = 30 # 1982 + 43 = 2024
# 赋年份
data1['year'] = assign_years(total_days1, start_year1, years1)
data2['year'] = assign_years(total_days2, start_year2, years2)
data3['year'] = assign_years(total_days3, start_year3, years3)
data4['year'] = assign_years(total_days4, start_year4, years4)

# 选取1985-2014年数据
data_selected1 = data1[(data1['year'] >= 1985) & (data1['year'] <= 2014)].copy()
data_selected2 = data2[(data2['year'] >= 1985) & (data2['year'] <= 2014)].copy()
data_selected3 = data3[(data3['year'] >= 1985) & (data3['year'] <= 2014)].copy()
data_selected4 = data4[(data4['year'] >= 1985) & (data4['year'] <= 2014)].copy()

# 给每年内的天数编号，假设每年365天，且数据顺序是连续的
# 这里用groupby cumcount生成天数索引
data_selected1['day_of_year'] = data_selected1.groupby('year').cumcount() + 1
data_selected2['day_of_year'] = data_selected2.groupby('year').cumcount() + 1
data_selected3['day_of_year'] = data_selected3.groupby('year').cumcount() + 1
data_selected4['day_of_year'] = data_selected4.groupby('year').cumcount() + 1

# 计算每天的均值和标准差
daily_mean1 = data_selected1.groupby('day_of_year')['prediction'].mean()
# daily_std1 = data_selected1.groupby('day_of_year')['prediction'].std()
daily_mean2 = data_selected2.groupby('day_of_year')['prediction'].mean()
# daily_std2 = data_selected2.groupby('day_of_year')['prediction'].std()
daily_mean3 = data_selected3.groupby('day_of_year')['prediction'].mean()
# daily_std3 = data_selected3.groupby('day_of_year')['prediction'].std()
daily_mean4 = data_selected4.groupby('day_of_year')['prediction'].mean()
# daily_std4 = data_selected4.groupby('day_of_year')['prediction'].std()

# daily_mean 是365行，daily_std 也是365行
# 如果你想要标准差只有一行（即对所有天数的标准差），可以这样：
overall_std1 = data_selected1['prediction'].std()
overall_std2 = data_selected2['prediction'].std()
overall_std3 = data_selected3['prediction'].std()
overall_std4 = data_selected4['prediction'].std()


# 先定义一个函数，方便复用
def standardize_all_data(data, daily_mean, overall_std):
    # 给每年内的天数编号
    data['day_of_year'] = data.groupby('year').cumcount() + 1
    # 减去对应天的均值
    data['prediction_std'] = data['prediction'] - data['day_of_year'].map(daily_mean)
    # 除以整体标准差
    data['prediction_std'] = data['prediction_std'] / overall_std
    return data
# 对所有数据集的所有数据做标准化
data1 = standardize_all_data(data1, daily_mean1, overall_std1)
data2 = standardize_all_data(data2, daily_mean2, overall_std2)
data3 = standardize_all_data(data3, daily_mean3, overall_std3)
data4 = standardize_all_data(data4, daily_mean4, overall_std4)

'''

计算大于97.5百分位的天数


'''

threshold = 0.041487
def count_days_above_threshold(data, threshold):
    # 先确保有 year 列
    if 'year' not in data.columns:
        raise ValueError("DataFrame中缺少 'year' 列")
    # 计算每年中 prediction_std > threshold 的天数
    count = data[data['prediction_std'] > threshold].groupby('year').size()
    return count
count1 = count_days_above_threshold(data1, threshold)
count2 = count_days_above_threshold(data2, threshold)
count3 = count_days_above_threshold(data3, threshold)
count4 = count_days_above_threshold(data4, threshold)
# print("data1 每年大于阈值的天数：")
# print(count1)
# print("\ndata2 每年大于阈值的天数：")
# print(count2)
# print("\ndata3 每年大于阈值的天数：")
# print(count3)
# print("\ndata4 每年大于阈值的天数：")
# print(count4)

import matplotlib.pyplot as plt
plt.figure(figsize=(6, 4))
# 绘制四组数据
plt.axhline(y=0.054897, color='black', linestyle='--', linewidth=1)
plt.plot(count1.index, count1.values/365, label='Era5', marker='o',markersize=0, linewidth=1.5)
plt.plot(count2.index, count2.values/365, label='Merra2', marker='o',markersize=0, linewidth=1.5)
plt.plot(count3.index, count3.values/365, label='JRA55', marker='o',markersize=0, linewidth=1.5)
plt.plot(count4.index, count4.values/365, label='GLDAS', marker='o',markersize=0, linewidth=1.5)
plt.xlabel('Year')
plt.ylabel('Proportion of days exceeding the EM')
# plt.title('Number of days per year with prediction_std > -0.105')
plt.legend()
# plt.grid(True)
# 设置x轴主刻度间隔为5年，方便阅读
plt.gca().xaxis.set_major_locator(plt.MultipleLocator(5))
plt.tight_layout()
plt.savefig('/home/gis/lxh/结果图/Fig1b.png', dpi=300)
plt.show()
'''
计算他们的趋势
'''
from scipy.stats import linregress
from scipy.stats import linregress


def calc_linear_trend_percent_per_decade(count_series, start_year, end_year):
    # 筛选指定年份范围的数据
    filtered = count_series[(count_series.index >= start_year) & (count_series.index <= end_year)]
    x = filtered.index.values
    y = filtered.values

    # 线性回归
    slope, intercept, r_value, p_value, std_err = linregress(x, y)


    return slope, intercept, r_value, p_value, std_err
start_year = 1982
end_year = 2024
slope1, intercept1, r1, p1, err1 = calc_linear_trend_percent_per_decade(count1, start_year, end_year)
slope2, intercept2, r2, p2, err2 = calc_linear_trend_percent_per_decade(count2, start_year, end_year)
# slope3, intercept3, r3, p3, err3 = calc_linear_trend_percent_per_decade(count3, start_year, end_year)
# slope4, intercept4, r4, p4, err4 = calc_linear_trend_in_range(count4, start_year, end_year)
print(f"data1 1982-2002年线性趋势: 斜率={slope1:.4f}, 截距={intercept1:.2f}, R²={r1**2:.4f}, p值={p1:.4e}")
print(f"data2 1982-2002年线性趋势: 斜率={slope2:.4f}, 截距={intercept2:.2f}, R²={r2**2:.4f}, p值={p2:.4e}")
# print(f"data3 1982-2002年线性趋势: 斜率={slope3:.4f}, 截距={intercept3:.2f}, R²={r3**2:.4f}, p值={p3:.4e}")
# print(f"data4 1982-2002年线性趋势: 斜率={slope4:.4f}, 截距={intercept4:.2f}, R²={r4**2:.4f}, p值={p4:.4e}")

import matplotlib.pyplot as plt
# 斜率数据和对应标签
slopes = [slope1, slope2]
labels = ['Era5', 'Merra2']
plt.figure(figsize=(2, 4))
bars = plt.bar(labels, slopes, color=['tab:blue', 'tab:orange', 'tab:green', 'tab:red'])
# 在柱子上显示斜率数值
# for bar, slope in zip(bars, slopes):
#     height = bar.get_height()
#     plt.text(bar.get_x() + bar.get_width()/2, height,
#              f'{slope:.4f}', ha='center', va='bottom', fontsize=12)
plt.ylabel('linear trend')
plt.title('1982-2024')
plt.axhline(y=0.274121, color='black', linestyle='--', linewidth=1, marker='o', markersize=0, zorder=8, alpha=1.0)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
# plt.xlim(1979.5, 2024.5)
plt.ylim(0, 10)
plt.savefig('/home/gis/lxh/结果图/Fig1c.png', dpi=300)
plt.show()


start_year = 1985
end_year = 2014
slope1, intercept1, r1, p1, err1 = calc_linear_trend_percent_per_decade(count1, start_year, end_year)
slope2, intercept2, r2, p2, err2 = calc_linear_trend_percent_per_decade(count2, start_year, end_year)
slope3, intercept3, r3, p3, err3 = calc_linear_trend_percent_per_decade(count3, start_year, end_year)
slope4, intercept4, r4, p4, err4 = calc_linear_trend_percent_per_decade(count4, start_year, end_year)
print(f"data1 1982-2002年线性趋势: 斜率={slope1:.4f}, 截距={intercept1:.2f}, R²={r1**2:.4f}, p值={p1:.4e}")
print(f"data2 1982-2002年线性趋势: 斜率={slope2:.4f}, 截距={intercept2:.2f}, R²={r2**2:.4f}, p值={p2:.4e}")
print(f"data3 1982-2002年线性趋势: 斜率={slope3:.4f}, 截距={intercept3:.2f}, R²={r3**2:.4f}, p值={p3:.4e}")
print(f"data4 1982-2002年线性趋势: 斜率={slope4:.4f}, 截距={intercept4:.2f}, R²={r4**2:.4f}, p值={p4:.4e}")

import matplotlib.pyplot as plt
# 斜率数据和对应标签
slopes = [slope1, slope2, slope3, slope4]
labels = ['Era5', 'Merra2', 'JRA55', 'GLDAS']
plt.figure(figsize=(4, 4))
bars = plt.bar(labels, slopes, color=['tab:blue', 'tab:orange', 'tab:green', 'tab:red'])
# 在柱子上显示斜率数值
# for bar, slope in zip(bars, slopes):
#     height = bar.get_height()
#     plt.text(bar.get_x() + bar.get_width()/2, height,
#              f'{slope:.4f}', ha='center', va='bottom', fontsize=12)
plt.ylabel('linear trend')
plt.title('1985-2014')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.axhline(y=0.382605, color='black', linestyle='--', linewidth=1, marker='o', markersize=0, zorder=8, alpha=1.0)
plt.tight_layout()
plt.ylim(0, 10)
plt.savefig('/home/gis/lxh/结果图/Fig1d.png', dpi=300)
plt.show()


'''

'''


import matplotlib.pyplot as plt
# 计算每年标准化后的年均值
yearly_avg1 = data1.groupby('year')['prediction'].mean()
yearly_avg2 = data2.groupby('year')['prediction'].mean()
yearly_avg3 = data3.groupby('year')['prediction'].mean()
yearly_avg4 = data4.groupby('year')['prediction'].mean()


# 处理数据，先计算年均值（未归一化），不返回日数据
# 处理数据
import matplotlib.pyplot as plt
# 读取GIMMS数据并处理年份
gimms_raw = pd.read_csv('/mnt/hdb/LXH/Jieguo/Fig1/yearly_mean_normalized_LAI.csv')
expected_years = list(range(1982, 2021))
if len(gimms_raw) > len(expected_years):
    gimms_raw = gimms_raw.iloc[:len(expected_years)]
elif len(gimms_raw) < len(expected_years):
    raise ValueError(f"GIMMS数据行数({len(gimms_raw)})少于预期年份数({len(expected_years)})，请检查数据文件。")
gimms_raw['year'] = expected_years
yearly_avg_gimms = gimms_raw.set_index('year')['Mean_Normalized_LAI']
'''
计算相关性
/mnt/hdb/LXH/Jieguo/Fig1/GIMMS.csv为没有进行标准话的数据
'''
gimms_raw2 = pd.read_csv('/mnt/hdb/LXH/Jieguo/Fig1/GIMMS.csv')
expected_years = list(range(1982, 2021))
if len(gimms_raw2) > len(expected_years):
    gimms_raw2 = gimms_raw2.iloc[:len(expected_years)]
elif len(gimms_raw2) < len(expected_years):
    raise ValueError(f"GIMMS数据行数({len(gimms_raw2)})少于预期年份数({len(expected_years)})，请检查数据文件。")
gimms_raw2['year'] = expected_years
yearly_avg_gimms2 = gimms_raw2.set_index('year')['GIMMS']


from scipy.stats import pearsonr, spearmanr
def calculate_correlation(data, yearly_avg, start_year, end_year):
    # 选择年份区间
    data_selected = data.loc[start_year:end_year]
    yearly_selected = yearly_avg.loc[start_year:end_year]
    # 对齐索引，确保年份一致
    combined = pd.concat([data_selected, yearly_selected], axis=1, join='inner').dropna()
    x = combined.iloc[:, 0]
    y = combined.iloc[:, 1]
    # 计算Pearson相关系数及p值
    pearson_corr, pearson_p = pearsonr(x, y)
    # 计算Spearman相关系数及p值
    spearman_corr, spearman_p = spearmanr(x, y)
    return {
        'Pearson_corr': pearson_corr,
        'Pearson_p': pearson_p,
        'Spearman_corr': spearman_corr,
        'Spearman_p': spearman_p
    }


# 计算四组数据与 yearly_avg_gimms 的相关性
start_year = 1982
end_year = 2020
# 20
yearly_mean1 = data1.groupby('year')['prediction'].mean()
yearly_mean2 = data2.groupby('year')['prediction'].mean()
yearly_mean3 = data3.groupby('year')['prediction'].mean()
yearly_mean4 = data4.groupby('year')['prediction'].mean()
# 计算相关性时用未标准化的年均值
corr1 = calculate_correlation(yearly_mean1, yearly_avg_gimms2, start_year, end_year)
corr2 = calculate_correlation(yearly_mean2, yearly_avg_gimms2, start_year, end_year)
corr3 = calculate_correlation(yearly_mean3, yearly_avg_gimms2, start_year, end_year)
corr4 = calculate_correlation(yearly_mean4, yearly_avg_gimms2, start_year, end_year)
print(f"Correlation ERA5 (mean) vs yearly_avg_gimms: {corr1}")
print(f"Correlation MERRA (mean) vs yearly_avg_gimms: {corr2}")
print(f"Correlation JRA55 (mean) vs yearly_avg_gimms: {corr3}")
print(f"Correlation GLDAS (mean) vs yearly_avg_gimms: {corr4}")



'''
标准化之后进行可视化
'''

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import matplotlib.pyplot as plt
# 假设 data1 和 data3 中有 'year' 和 'prediction_std' 列
# 将 data1 和 data3 按年份分组，生成字典 {year: array_of_values}
daily_data_era5 = {year: group['prediction_std'].values for year, group in data1.groupby('year')}
daily_data_merra = {year: group['prediction_std'].values for year, group in data2.groupby('year')}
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
color_era5_base = '#6699CC'
color_merra_base = '#90EE90'
for year, values in daily_data_era5.items():
    x = np.full(len(values), year) - 0.15
    colors = []
    for v in values:
        if y1 < v < y2:
            # 虚线之间，颜色变浅
            colors.append(mcolors.to_rgba(color_era5_base, alpha=light_alpha))
        else:
            # 虚线外，颜色正常
            colors.append(mcolors.to_rgba(color_era5_base, alpha=base_alpha))
    plt.scatter(x, values, color=colors, s=10)
for year, values in daily_data_merra.items():
    x = np.full(len(values), year) + 0.15
    colors = []
    for v in values:
        if y1 < v < y2:
            colors.append(mcolors.to_rgba(color_merra_base, alpha=light_alpha))
        else:
            colors.append(mcolors.to_rgba(color_merra_base, alpha=base_alpha))
    plt.scatter(x, values, color=colors, s=10)
# 也可以叠加之前的年均值曲线，示例：

plt.plot(yearly_avg1.index, yearly_avg1.values, label='ERA5', color='blue', markersize=0, linewidth=1.5,marker='o')
plt.plot(yearly_avg2.index, yearly_avg2.values, label='Merra2', color='green', markersize=0, linewidth=1.5,marker='o')
plt.plot(yearly_avg3.index, yearly_avg3.values, label='JRA55', color='orange',markersize=0, linewidth=1.5 , marker='o')
# plt.plot(yearly_avg4.index, yearly_avg4.values, label='GLDAS', color='purple', markersize=0, linewidth=1.5,marker='o')
# 绘制GIMMS数据
# plt.plot(yearly_avg_gimms.index, yearly_avg_gimms.values, label='GIMMS', color='black', markersize=0, linewidth=1.5,marker='o')

# plt.plot(yearly_avg1.index, yearly_avg1.values, label='ERA5 Yearly Mean', color='blue', marker='o')
# plt.plot(yearly_avg3.index, yearly_avg3.values, label='MERRA Yearly Mean', color='orange', marker='o')
plt.xlabel('Year', fontsize=15)
plt.ylabel('LAI', fontsize=15)
plt.axhline(y=-0.333278, color='black', linestyle='--', linewidth=1)
plt.axhline(y=0.041487, color='black', linestyle='--', linewidth=1)
# plt.title('Daily and Yearly Mean Standardized Predictions for ERA5 and MERRA')
plt.legend()
plt.grid(True)
plt.rcParams.update({'font.size': 14})
plt.xticks(range(1980, 2025), fontsize=14)
plt.yticks(fontsize=14)
plt.xlim(1979.5, 2024.5)
plt.ylim(-1, -0.9)
# 设置x轴主刻度间隔为5年
plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(5))
# 设置y轴主刻度间隔为0.05
plt.gca().yaxis.set_major_locator(ticker.MultipleLocator(0.2))
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(loc='upper left', ncol=7)
plt.savefig('/home/gis/lxh/结果图/Fig1a.png', dpi=300)
plt.show()





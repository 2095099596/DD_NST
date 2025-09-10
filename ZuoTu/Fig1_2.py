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
JRA55_path1 = '/home/gis/lxh/Model/Adam26/TAI_JPARR_365.csv'
JRA55_path2 = '/home/gis/lxh/Model/Adam26/TAI_JRA55_365_10d.csv'
JRA55_path3 = '/home/gis/lxh/Model/Adam26/TAI_JRA55_365_10d_30d.csv'
JRA55_path4 = '/home/gis/lxh/Model/Adam26/TAI_JRA55_365_30d_90d.csv'
JRA55_path5 = '/home/gis/lxh/Model/Adam26/TAI_JRA55_365_90d_1y.csv'
JRA55_path6 = '/home/gis/lxh/Model/Adam26/TAI_JRA55_365_1y.csv'

ERA5_path1 = '/home/gis/lxh/Model/Adam26/TAI_ERA5_365.csv'
ERA5_path2 = '/home/gis/lxh/Model/Adam26/TAI_ERA5_365_10d.csv'
ERA5_path3 = '/home/gis/lxh/Model/Adam26/TAI_ERA5_365_10d_30d.csv'
ERA5_path4 = '/home/gis/lxh/Model/Adam26/TAI_ERA5_365_30d_90d.csv'
ERA5_path5 = '/home/gis/lxh/Model/Adam26/TAI_ERA5_365_90d_1y.csv'
ERA5_path6 = '/home/gis/lxh/Model/Adam26/TAI_ERA5_365_1y.csv'

GLDAS_path1 = '/home/gis/lxh/Model/Adam26/TAI_GLDAS_365.csv'
GLDAS_path2 = '/home/gis/lxh/Model/Adam26/TAI_GLDAS_365_10d.csv'
GLDAS_path3 = '/home/gis/lxh/Model/Adam26/TAI_GLDAS_365_10d_30d.csv'
GLDAS_path4 = '/home/gis/lxh/Model/Adam26/TAI_GLDAS_365_30d_90d.csv'
GLDAS_path5 = '/home/gis/lxh/Model/Adam26/TAI_GLDAS_365_90d_1y.csv'
GLDAS_path6 = '/home/gis/lxh/Model/Adam26/TAI_GLDAS_365_1y.csv'

MERRA2_path1 = '/home/gis/lxh/Model/Adam26/TAI_MERRA_365_1.csv'
MERRA2_path2 = '/home/gis/lxh/Model/Adam26/TAI_MERRA2_365_10d.csv'
MERRA2_path3 = '/home/gis/lxh/Model/Adam26/TAI_MERRA2_365_10d_30d.csv'
MERRA2_path4 = '/home/gis/lxh/Model/Adam26/TAI_MERRA2_365_30d_90d.csv'
MERRA2_path5 = '/home/gis/lxh/Model/Adam26/TAI_MERRA2_365_90d_1y.csv'
MERRA2_path6 = '/home/gis/lxh/Model/Adam26/TAI_MERRA2_365_1y.csv'





# 读取JRA55数据
data1 = pd.read_csv(JRA55_path1)
data2 = pd.read_csv(JRA55_path2)
data3 = pd.read_csv(JRA55_path3)
data4 = pd.read_csv(JRA55_path4)
data5 = pd.read_csv(JRA55_path5)
data6 = pd.read_csv(JRA55_path6)
# 读取ERA5数据
data_era5_1 = pd.read_csv(ERA5_path1)
data_era5_2 = pd.read_csv(ERA5_path2)
data_era5_3 = pd.read_csv(ERA5_path3)
data_era5_4 = pd.read_csv(ERA5_path4)
data_era5_5 = pd.read_csv(ERA5_path5)
data_era5_6 = pd.read_csv(ERA5_path6)
# 读取GLDAS数据
data_gldas_1 = pd.read_csv(GLDAS_path1)
data_gldas_2 = pd.read_csv(GLDAS_path2)
data_gldas_3 = pd.read_csv(GLDAS_path3)
data_gldas_4 = pd.read_csv(GLDAS_path4)
data_gldas_5 = pd.read_csv(GLDAS_path5)
data_gldas_6 = pd.read_csv(GLDAS_path6)
# 读取MERRA2数据
data_merra2_1 = pd.read_csv(MERRA2_path1)[2*365:]
data_merra2_2 = pd.read_csv(MERRA2_path2)
data_merra2_3 = pd.read_csv(MERRA2_path3)
data_merra2_4 = pd.read_csv(MERRA2_path4)
data_merra2_5 = pd.read_csv(MERRA2_path5)
data_merra2_6 = pd.read_csv(MERRA2_path6)

# print(data_merra2_1)
# print(data_era5_2)
# print(data_era5_3)
# print(data_era5_4)


# JRA55数据长度
total_days1 = len(data1)
total_days2 = len(data2)
total_days3 = len(data3)
total_days4 = len(data4)
total_days5 = len(data5)
total_days6 = len(data6)
# ERA5数据长度
total_days_era5_1 = len(data_era5_1)
total_days_era5_2 = len(data_era5_2)
total_days_era5_3 = len(data_era5_3)
total_days_era5_4 = len(data_era5_4)
total_days_era5_5 = len(data_era5_5)
total_days_era5_6 = len(data_era5_6)
# GLDAS数据长度
total_days_gldas_1 = len(data_gldas_1)
total_days_gldas_2 = len(data_gldas_2)
total_days_gldas_3 = len(data_gldas_3)
total_days_gldas_4 = len(data_gldas_4)
total_days_gldas_5 = len(data_gldas_5)
total_days_gldas_6 = len(data_gldas_6)
# MERRA2数据长度
total_days_merra2_1 = len(data_merra2_1)
total_days_merra2_2 = len(data_merra2_2)
total_days_merra2_3 = len(data_merra2_3)
total_days_merra2_4 = len(data_merra2_4)
total_days_merra2_5 = len(data_merra2_5)
total_days_merra2_6 = len(data_merra2_6)



start_year1 = 1985
start_year2 = 1982
start_year3 = 1985
start_year4 = 1982


years1 = 39  # 1982 + 43 = 2024
years2 = 43  # 1982 + 43 = 2024
years3 = 30  # 1982 + 43 = 2024
years4 = 43  # 1982 + 43 = 2024

# 赋年份（JRA55数据）
data1['year'] = assign_years(total_days1, start_year1, years1)
data2['year'] = assign_years(total_days1, start_year1, years1)
data3['year'] = assign_years(total_days1, start_year1, years1)
data4['year'] = assign_years(total_days1, start_year1, years1)
data5['year'] = assign_years(total_days1, start_year1, years1)
data6['year'] = assign_years(total_days1, start_year1, years1)
# 如果你还需要对ERA5、GLDAS、MERRA2数据赋年份，类似操作如下：
# ERA5数据赋年份
data_era5_1['year'] = assign_years(total_days_era5_2, start_year2, years2)
data_era5_2['year'] = assign_years(total_days_era5_2, start_year2, years2)
data_era5_3['year'] = assign_years(total_days_era5_2, start_year2, years2)
data_era5_4['year'] = assign_years(total_days_era5_2, start_year2, years2)
data_era5_5['year'] = assign_years(total_days_era5_2, start_year2, years2)
data_era5_6['year'] = assign_years(total_days_era5_2, start_year2, years2)
# GLDAS数据赋年份
data_gldas_1['year'] = assign_years(total_days_gldas_3, start_year3, years3)
data_gldas_2['year'] = assign_years(total_days_gldas_3, start_year3, years3)
data_gldas_3['year'] = assign_years(total_days_gldas_3, start_year3, years3)
data_gldas_4['year'] = assign_years(total_days_gldas_3, start_year3, years3)
data_gldas_5['year'] = assign_years(total_days_gldas_3, start_year3, years3)
data_gldas_6['year'] = assign_years(total_days_gldas_3, start_year3, years3)
# MERRA2数据赋年份
data_merra2_1['year'] = assign_years(total_days_merra2_4, start_year4, years4)
data_merra2_2['year'] = assign_years(total_days_merra2_4, start_year4, years4)
data_merra2_3['year'] = assign_years(total_days_merra2_4, start_year4, years4)
data_merra2_4['year'] = assign_years(total_days_merra2_4, start_year4, years4)
data_merra2_5['year'] = assign_years(total_days_merra2_4, start_year4, years4)
data_merra2_6['year'] = assign_years(total_days_merra2_4, start_year4, years4)


# 选取1985-2014年数据（JRA55）
data_selected1 = data1[(data1['year'] >= 1985) & (data1['year'] <= 2014)].copy()
data_selected2 = data2[(data2['year'] >= 1985) & (data2['year'] <= 2014)].copy()
data_selected3 = data3[(data3['year'] >= 1985) & (data3['year'] <= 2014)].copy()
data_selected4 = data4[(data4['year'] >= 1985) & (data4['year'] <= 2014)].copy()
data_selected5 = data5[(data5['year'] >= 1985) & (data5['year'] <= 2014)].copy()
data_selected6 = data6[(data6['year'] >= 1985) & (data6['year'] <= 2014)].copy()
# 如果需要对ERA5数据选取同样时间段
data_era5_selected1 = data_era5_1[(data_era5_1['year'] >= 1985) & (data_era5_1['year'] <= 2014)].copy()
data_era5_selected2 = data_era5_2[(data_era5_2['year'] >= 1985) & (data_era5_2['year'] <= 2014)].copy()
data_era5_selected3 = data_era5_3[(data_era5_3['year'] >= 1985) & (data_era5_3['year'] <= 2014)].copy()
data_era5_selected4 = data_era5_4[(data_era5_4['year'] >= 1985) & (data_era5_4['year'] <= 2014)].copy()
data_era5_selected5 = data_era5_5[(data_era5_5['year'] >= 1985) & (data_era5_5['year'] <= 2014)].copy()
data_era5_selected6 = data_era5_6[(data_era5_6['year'] >= 1985) & (data_era5_6['year'] <= 2014)].copy()
# GLDAS数据选取
data_gldas_selected1 = data_gldas_1[(data_gldas_1['year'] >= 1985) & (data_gldas_1['year'] <= 2014)].copy()
data_gldas_selected2 = data_gldas_2[(data_gldas_2['year'] >= 1985) & (data_gldas_2['year'] <= 2014)].copy()
data_gldas_selected3 = data_gldas_3[(data_gldas_3['year'] >= 1985) & (data_gldas_3['year'] <= 2014)].copy()
data_gldas_selected4 = data_gldas_4[(data_gldas_4['year'] >= 1985) & (data_gldas_4['year'] <= 2014)].copy()
data_gldas_selected5 = data_gldas_5[(data_gldas_5['year'] >= 1985) & (data_gldas_5['year'] <= 2014)].copy()
data_gldas_selected6 = data_gldas_6[(data_gldas_6['year'] >= 1985) & (data_gldas_6['year'] <= 2014)].copy()
# MERRA2数据选取
data_merra2_selected1 = data_merra2_1[(data_merra2_1['year'] >= 1985) & (data_merra2_1['year'] <= 2014)].copy()
data_merra2_selected2 = data_merra2_2[(data_merra2_2['year'] >= 1985) & (data_merra2_2['year'] <= 2014)].copy()
data_merra2_selected3 = data_merra2_3[(data_merra2_3['year'] >= 1985) & (data_merra2_3['year'] <= 2014)].copy()
data_merra2_selected4 = data_merra2_4[(data_merra2_4['year'] >= 1985) & (data_merra2_4['year'] <= 2014)].copy()
data_merra2_selected5 = data_merra2_5[(data_merra2_5['year'] >= 1985) & (data_merra2_5['year'] <= 2014)].copy()
data_merra2_selected6 = data_merra2_6[(data_merra2_6['year'] >= 1985) & (data_merra2_6['year'] <= 2014)].copy()



# 给每年内的天数编号，假设每年365天，且数据顺序是连续的
# 这里用groupby cumcount生成天数索引
data_selected1['day_of_year'] = data_selected1.groupby('year').cumcount() + 1
data_selected2['day_of_year'] = data_selected2.groupby('year').cumcount() + 1
data_selected3['day_of_year'] = data_selected3.groupby('year').cumcount() + 1
data_selected4['day_of_year'] = data_selected4.groupby('year').cumcount() + 1
data_selected5['day_of_year'] = data_selected5.groupby('year').cumcount() + 1
data_selected6['day_of_year'] = data_selected6.groupby('year').cumcount() + 1

# 为选取的ERA5数据添加每年中的天数索引（day_of_year）
data_era5_selected1['day_of_year'] = data_era5_selected1.groupby('year').cumcount() + 1
data_era5_selected2['day_of_year'] = data_era5_selected2.groupby('year').cumcount() + 1
data_era5_selected3['day_of_year'] = data_era5_selected3.groupby('year').cumcount() + 1
data_era5_selected4['day_of_year'] = data_era5_selected4.groupby('year').cumcount() + 1
data_era5_selected5['day_of_year'] = data_era5_selected5.groupby('year').cumcount() + 1
data_era5_selected6['day_of_year'] = data_era5_selected6.groupby('year').cumcount() + 1
# 为选取的GLDAS数据添加每年中的天数索引（day_of_year）
data_gldas_selected1['day_of_year'] = data_gldas_selected1.groupby('year').cumcount() + 1
data_gldas_selected2['day_of_year'] = data_gldas_selected2.groupby('year').cumcount() + 1
data_gldas_selected3['day_of_year'] = data_gldas_selected3.groupby('year').cumcount() + 1
data_gldas_selected4['day_of_year'] = data_gldas_selected4.groupby('year').cumcount() + 1
data_gldas_selected5['day_of_year'] = data_gldas_selected5.groupby('year').cumcount() + 1
data_gldas_selected6['day_of_year'] = data_gldas_selected6.groupby('year').cumcount() + 1
# 为选取的MERRA2数据添加每年中的天数索引（day_of_year）
data_merra2_selected1['day_of_year'] = data_merra2_selected1.groupby('year').cumcount() + 1
data_merra2_selected2['day_of_year'] = data_merra2_selected2.groupby('year').cumcount() + 1
data_merra2_selected3['day_of_year'] = data_merra2_selected3.groupby('year').cumcount() + 1
data_merra2_selected4['day_of_year'] = data_merra2_selected4.groupby('year').cumcount() + 1
data_merra2_selected5['day_of_year'] = data_merra2_selected5.groupby('year').cumcount() + 1
data_merra2_selected6['day_of_year'] = data_merra2_selected6.groupby('year').cumcount() + 1



# 计算每天的均值和标准差
daily_mean1 = data_selected1.groupby('day_of_year')['prediction'].mean()
# daily_std1 = data_selected1.groupby('day_of_year')['prediction'].std()
daily_mean2 = data_selected2.groupby('day_of_year')['prediction'].mean()
# daily_std2 = data_selected2.groupby('day_of_year')['prediction'].std()
daily_mean3 = data_selected3.groupby('day_of_year')['prediction'].mean()
# daily_std3 = data_selected3.groupby('day_of_year')['prediction'].std()
daily_mean4 = data_selected4.groupby('day_of_year')['prediction'].mean()
# daily_std4 = data_selected4.groupby('day_of_year')['prediction'].std()
daily_mean5 = data_selected5.groupby('day_of_year')['prediction'].mean()
# daily_std3 = data_selected3.groupby('day_of_year')['prediction'].std()
daily_mean6 = data_selected6.groupby('day_of_year')['prediction'].mean()
# daily_std4 = data_selected4.groupby('day_of_year')['prediction'].std()

# 计算ERA5选取数据中每天的均值（prediction列）
daily_mean_era5_1 = data_era5_selected1.groupby('day_of_year')['prediction'].mean()
daily_mean_era5_2 = data_era5_selected2.groupby('day_of_year')['prediction'].mean()
daily_mean_era5_3 = data_era5_selected3.groupby('day_of_year')['prediction'].mean()
daily_mean_era5_4 = data_era5_selected4.groupby('day_of_year')['prediction'].mean()
daily_mean_era5_5 = data_era5_selected5.groupby('day_of_year')['prediction'].mean()
daily_mean_era5_6 = data_era5_selected6.groupby('day_of_year')['prediction'].mean()

# 计算GLDAS选取数据中每天的均值（prediction列）
daily_mean_gldas_1 = data_gldas_selected1.groupby('day_of_year')['prediction'].mean()
daily_mean_gldas_2 = data_gldas_selected2.groupby('day_of_year')['prediction'].mean()
daily_mean_gldas_3 = data_gldas_selected3.groupby('day_of_year')['prediction'].mean()
daily_mean_gldas_4 = data_gldas_selected4.groupby('day_of_year')['prediction'].mean()
daily_mean_gldas_5 = data_gldas_selected5.groupby('day_of_year')['prediction'].mean()
daily_mean_gldas_6 = data_gldas_selected6.groupby('day_of_year')['prediction'].mean()

# 计算MERRA2选取数据中每天的均值（prediction列）
daily_mean_merra2_1 = data_merra2_selected1.groupby('day_of_year')['prediction'].mean()
daily_mean_merra2_2 = data_merra2_selected2.groupby('day_of_year')['prediction'].mean()
daily_mean_merra2_3 = data_merra2_selected3.groupby('day_of_year')['prediction'].mean()
daily_mean_merra2_4 = data_merra2_selected4.groupby('day_of_year')['prediction'].mean()
daily_mean_merra2_5 = data_merra2_selected5.groupby('day_of_year')['prediction'].mean()
daily_mean_merra2_6 = data_merra2_selected6.groupby('day_of_year')['prediction'].mean()


# daily_mean 是365行，daily_std 也是365行
# 如果你想要标准差只有一行（即对所有天数的标准差），可以这样：
overall_std1 = data_selected1['prediction'].std()
overall_std2 = data_selected2['prediction'].std()
overall_std3 = data_selected3['prediction'].std()
overall_std4 = data_selected4['prediction'].std()
overall_std5 = data_selected5['prediction'].std()
overall_std6 = data_selected6['prediction'].std()

# 计算ERA5选取数据中prediction列的整体标准差
overall_std_era5_1 = data_era5_selected1['prediction'].std()
overall_std_era5_2 = data_era5_selected2['prediction'].std()
overall_std_era5_3 = data_era5_selected3['prediction'].std()
overall_std_era5_4 = data_era5_selected4['prediction'].std()
overall_std_era5_5 = data_era5_selected5['prediction'].std()
overall_std_era5_6 = data_era5_selected6['prediction'].std()
# 计算GLDAS选取数据中prediction列的整体标准差
overall_std_gldas_1 = data_gldas_selected1['prediction'].std()
overall_std_gldas_2 = data_gldas_selected2['prediction'].std()
overall_std_gldas_3 = data_gldas_selected3['prediction'].std()
overall_std_gldas_4 = data_gldas_selected4['prediction'].std()
overall_std_gldas_5 = data_gldas_selected5['prediction'].std()
overall_std_gldas_6 = data_gldas_selected6['prediction'].std()
# 计算MERRA2选取数据中prediction列的整体标准差
overall_std_merra2_1 = data_merra2_selected1['prediction'].std()
overall_std_merra2_2 = data_merra2_selected2['prediction'].std()
overall_std_merra2_3 = data_merra2_selected3['prediction'].std()
overall_std_merra2_4 = data_merra2_selected4['prediction'].std()
overall_std_merra2_5 = data_merra2_selected5['prediction'].std()
overall_std_merra2_6 = data_merra2_selected6['prediction'].std()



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
data5 = standardize_all_data(data5, daily_mean5, overall_std5)
data6 = standardize_all_data(data6, daily_mean6, overall_std6)
print(data_era5_4)
# 对ERA5数据集的所有数据做标准化
data_era5_1 = standardize_all_data(data_era5_1, daily_mean_era5_1, overall_std_era5_1)
data_era5_2 = standardize_all_data(data_era5_2, daily_mean_era5_2, overall_std_era5_2)
data_era5_3 = standardize_all_data(data_era5_3, daily_mean_era5_3, overall_std_era5_3)
data_era5_4 = standardize_all_data(data_era5_4, daily_mean_era5_4, overall_std_era5_4)
data_era5_5 = standardize_all_data(data_era5_5, daily_mean_era5_5, overall_std_era5_5)
data_era5_6 = standardize_all_data(data_era5_6, daily_mean_era5_6, overall_std_era5_6)

print(data_era5_4)
# 对GLDAS数据集的所有数据做标准化
data_gldas_1 = standardize_all_data(data_gldas_selected1, daily_mean_gldas_1, overall_std_gldas_1)
data_gldas_2 = standardize_all_data(data_gldas_selected2, daily_mean_gldas_2, overall_std_gldas_2)
data_gldas_3 = standardize_all_data(data_gldas_selected3, daily_mean_gldas_3, overall_std_gldas_3)
data_gldas_4 = standardize_all_data(data_gldas_selected4, daily_mean_gldas_4, overall_std_gldas_4)
data_gldas_5 = standardize_all_data(data_gldas_selected5, daily_mean_gldas_5, overall_std_gldas_5)
data_gldas_6 = standardize_all_data(data_gldas_selected6, daily_mean_gldas_6, overall_std_gldas_6)
# 对MERRA2数据集的所有数据做标准化
data_merra2_1 = standardize_all_data(data_merra2_1, daily_mean_merra2_1, overall_std_merra2_1)
data_merra2_2 = standardize_all_data(data_merra2_2, daily_mean_merra2_2, overall_std_merra2_2)
data_merra2_3 = standardize_all_data(data_merra2_3, daily_mean_merra2_3, overall_std_merra2_3)
data_merra2_4 = standardize_all_data(data_merra2_4, daily_mean_merra2_4, overall_std_merra2_4)
data_merra2_5 = standardize_all_data(data_merra2_5, daily_mean_merra2_5, overall_std_merra2_5)
data_merra2_6 = standardize_all_data(data_merra2_6, daily_mean_merra2_6, overall_std_merra2_6)
print(data_merra2_6)

annual_mean1 = data1.groupby('year')['prediction_std'].mean()
annual_mean2 = data2.groupby('year')['prediction_std'].mean()
annual_mean3 = data3.groupby('year')['prediction_std'].mean()
annual_mean4 = data4.groupby('year')['prediction_std'].mean()
annual_mean5 = data5.groupby('year')['prediction_std'].mean()
annual_mean6 = data6.groupby('year')['prediction_std'].mean()
# 计算ERA5数据集按年份分组的prediction_std均值
annual_mean_era5_1 = data_era5_1.groupby('year')['prediction_std'].mean()
annual_mean_era5_2 = data_era5_2.groupby('year')['prediction_std'].mean()
annual_mean_era5_3 = data_era5_3.groupby('year')['prediction_std'].mean()
annual_mean_era5_4 = data_era5_4.groupby('year')['prediction_std'].mean()
annual_mean_era5_5 = data_era5_5.groupby('year')['prediction_std'].mean()
annual_mean_era5_6 = data_era5_6.groupby('year')['prediction_std'].mean()
# 计算GLDAS数据集按年份分组的prediction_std均值
annual_mean_gldas_1 = data_gldas_1.groupby('year')['prediction_std'].mean()
annual_mean_gldas_2 = data_gldas_2.groupby('year')['prediction_std'].mean()
annual_mean_gldas_3 = data_gldas_3.groupby('year')['prediction_std'].mean()
annual_mean_gldas_4 = data_gldas_4.groupby('year')['prediction_std'].mean()
annual_mean_gldas_5 = data_gldas_5.groupby('year')['prediction_std'].mean()
annual_mean_gldas_6 = data_gldas_6.groupby('year')['prediction_std'].mean()
# 计算MERRA2数据集按年份分组的prediction_std均值
annual_mean_merra2_1 = data_merra2_1.groupby('year')['prediction_std'].mean()
annual_mean_merra2_2 = data_merra2_2.groupby('year')['prediction_std'].mean()
annual_mean_merra2_3 = data_merra2_3.groupby('year')['prediction_std'].mean()
annual_mean_merra2_4 = data_merra2_4.groupby('year')['prediction_std'].mean()
annual_mean_merra2_5 = data_merra2_5.groupby('year')['prediction_std'].mean()
annual_mean_merra2_6 = data_merra2_6.groupby('year')['prediction_std'].mean()




from scipy.stats import linregress
from scipy.stats import linregress

import pandas as pd
from scipy.stats import linregress
import numpy as np


from scipy.stats import linregress
def calc_linear_trend_percent_per_decade(count_series, start_year, end_year):
    # 筛选指定年份范围的数据
    filtered = count_series[(count_series.index >= start_year) & (count_series.index <= end_year)]
    x = filtered.index.values
    y = filtered.values
    # print(f"x shape: {x.shape}, y shape: {y.shape}")
    # print(x)
    # print(y)
    # print(y)
    # 线性回归
    slope, intercept, r_value, p_value, std_err = linregress(x, y)
    # 计算该时间段的平均值
    mean_value = y.mean()
    # 计算百分比趋势，单位为 % per year
    slope_percent_per_year = (slope / mean_value) * 100
    # 转换为 % per decade
    slope_percent_per_decade = slope_percent_per_year * 10
    return slope, intercept, r_value, p_value, std_err, slope_percent_per_decade
# 先确保 float_year 是以年为单位的连续变量，且分母用365而非1000更合理
era5_datasets = [data_era5_1, data_era5_2, data_era5_3, data_era5_4, data_era5_5, data_era5_6]
# GLDAS数据集列表
gldas_datasets = [data_gldas_1, data_gldas_2, data_gldas_3, data_gldas_4, data_gldas_5, data_gldas_6]
# MERRA2数据集列表
merra2_datasets = [data_merra2_1, data_merra2_2, data_merra2_3, data_merra2_4, data_merra2_5, data_merra2_6]
# JRA55数据集列表（假设为data1~data6）
jra55_datasets = [data1, data2, data3, data4, data5, data6]
# 定义一个函数，给每个DataFrame添加'float_year'列
def add_float_year(datasets):
    for df in datasets:
        df['float_year'] = df['year'] + (df['day_of_year'] - 1) / 365.0

# 对所有数据集调用该函数
add_float_year(era5_datasets)
add_float_year(gldas_datasets)
add_float_year(merra2_datasets)
add_float_year(jra55_datasets)


start_year = 1982
end_year = 2024
start_year2 = 1985
end_year2 = 2014
# 传入的 Series 索引必须是 float_year
# 先设置索引为 float_year
data1.set_index('float_year', inplace=True)
data2.set_index('float_year', inplace=True)
data3.set_index('float_year', inplace=True)
data4.set_index('float_year', inplace=True)
data5.set_index('float_year', inplace=True)
data6.set_index('float_year', inplace=True)
# 设置ERA5数据集的float_year为索引
data_era5_1.set_index('float_year', inplace=True)
data_era5_2.set_index('float_year', inplace=True)
data_era5_3.set_index('float_year', inplace=True)
data_era5_4.set_index('float_year', inplace=True)
data_era5_5.set_index('float_year', inplace=True)
data_era5_6.set_index('float_year', inplace=True)
# 设置GLDAS数据集的float_year为索引
data_gldas_1.set_index('float_year', inplace=True)
data_gldas_2.set_index('float_year', inplace=True)
data_gldas_3.set_index('float_year', inplace=True)
data_gldas_4.set_index('float_year', inplace=True)
data_gldas_5.set_index('float_year', inplace=True)
data_gldas_6.set_index('float_year', inplace=True)
# 设置MERRA2数据集的float_year为索引
data_merra2_1.set_index('float_year', inplace=True)
data_merra2_2.set_index('float_year', inplace=True)
data_merra2_3.set_index('float_year', inplace=True)
data_merra2_4.set_index('float_year', inplace=True)
data_merra2_5.set_index('float_year', inplace=True)
data_merra2_6.set_index('float_year', inplace=True)

print(data_merra2_6['prediction_std'])
slope1, intercept1, r1, p1, err1, slope_percent1 = calc_linear_trend_percent_per_decade(data1['prediction_std'], start_year2, end_year2)
slope2, intercept2, r2, p2, err2, slope_percent2 = calc_linear_trend_percent_per_decade(data2['prediction_std'], start_year2, end_year2)
slope3, intercept3, r3, p3, err3, slope_percent3 = calc_linear_trend_percent_per_decade(data3['prediction_std'], start_year2, end_year2)
slope4, intercept4, r4, p4, err4, slope_percent4 = calc_linear_trend_percent_per_decade(data4['prediction_std'], start_year2, end_year2)
slope5, intercept5, r5, p5, err5, slope_percent5 = calc_linear_trend_percent_per_decade(data5['prediction_std'], start_year2, end_year2)
slope6, intercept6, r6, p6, err6, slope_percent6 = calc_linear_trend_percent_per_decade(data6['prediction_std'], start_year2, end_year2)
# 计算ERA5数据集的线性趋势及相关指标
slope_era5_1, intercept_era5_1, r_era5_1, p_era5_1, err_era5_1, slope_percent_era5_1 = calc_linear_trend_percent_per_decade(data_era5_1['prediction_std'], start_year, end_year)
slope_era5_2, intercept_era5_2, r_era5_2, p_era5_2, err_era5_2, slope_percent_era5_2 = calc_linear_trend_percent_per_decade(data_era5_2['prediction_std'], start_year, end_year)
slope_era5_3, intercept_era5_3, r_era5_3, p_era5_3, err_era5_3, slope_percent_era5_3 = calc_linear_trend_percent_per_decade(data_era5_3['prediction_std'], start_year, end_year)
slope_era5_4, intercept_era5_4, r_era5_4, p_era5_4, err_era5_4, slope_percent_era5_4 = calc_linear_trend_percent_per_decade(data_era5_4['prediction_std'], start_year, end_year)
slope_era5_5, intercept_era5_5, r_era5_5, p_era5_5, err_era5_5, slope_percent_era5_5 = calc_linear_trend_percent_per_decade(data_era5_5['prediction_std'], start_year, end_year)
slope_era5_6, intercept_era5_6, r_era5_6, p_era5_6, err_era5_6, slope_percent_era5_6 = calc_linear_trend_percent_per_decade(data_era5_6['prediction_std'], start_year, end_year)
# 计算GLDAS数据集的线性趋势及相关指标
slope_gldas_1, intercept_gldas_1, r_gldas_1, p_gldas_1, err_gldas_1, slope_percent_gldas_1 = calc_linear_trend_percent_per_decade(data_gldas_1['prediction_std'], start_year2, end_year2)
slope_gldas_2, intercept_gldas_2, r_gldas_2, p_gldas_2, err_gldas_2, slope_percent_gldas_2 = calc_linear_trend_percent_per_decade(data_gldas_2['prediction_std'], start_year2, end_year2)
slope_gldas_3, intercept_gldas_3, r_gldas_3, p_gldas_3, err_gldas_3, slope_percent_gldas_3 = calc_linear_trend_percent_per_decade(data_gldas_3['prediction_std'], start_year2, end_year2)
slope_gldas_4, intercept_gldas_4, r_gldas_4, p_gldas_4, err_gldas_4, slope_percent_gldas_4 = calc_linear_trend_percent_per_decade(data_gldas_4['prediction_std'], start_year2, end_year2)
slope_gldas_5, intercept_gldas_5, r_gldas_5, p_gldas_5, err_gldas_5, slope_percent_gldas_5 = calc_linear_trend_percent_per_decade(data_gldas_5['prediction_std'], start_year2, end_year2)
slope_gldas_6, intercept_gldas_6, r_gldas_6, p_gldas_6, err_gldas_6, slope_percent_gldas_6 = calc_linear_trend_percent_per_decade(data_gldas_6['prediction_std'], start_year2, end_year2)
# 计算MERRA2数据集的线性趋势及相关指标
slope_merra2_1, intercept_merra2_1, r_merra2_1, p_merra2_1, err_merra2_1, slope_percent_merra2_1 = calc_linear_trend_percent_per_decade(data_merra2_1['prediction_std'], start_year, end_year)
slope_merra2_2, intercept_merra2_2, r_merra2_2, p_merra2_2, err_merra2_2, slope_percent_merra2_2 = calc_linear_trend_percent_per_decade(data_merra2_2['prediction_std'], start_year, end_year)
slope_merra2_3, intercept_merra2_3, r_merra2_3, p_merra2_3, err_merra2_3, slope_percent_merra2_3 = calc_linear_trend_percent_per_decade(data_merra2_3['prediction_std'], start_year, end_year)
slope_merra2_4, intercept_merra2_4, r_merra2_4, p_merra2_4, err_merra2_4, slope_percent_merra2_4 = calc_linear_trend_percent_per_decade(data_merra2_4['prediction_std'], start_year, end_year)
slope_merra2_5, intercept_merra2_5, r_merra2_5, p_merra2_5, err_merra2_5, slope_percent_merra2_5 = calc_linear_trend_percent_per_decade(data_merra2_5['prediction_std'], start_year, end_year)
slope_merra2_6, intercept_merra2_6, r_merra2_6, p_merra2_6, err_merra2_6, slope_percent_merra2_6 = calc_linear_trend_percent_per_decade(data_merra2_6['prediction_std'], start_year, end_year)



import matplotlib.pyplot as plt
import numpy as np
# 各数据集的斜率列表
slopes_era5 = [slope_era5_1, slope_era5_2, slope_era5_3, slope_era5_4, slope_era5_5, slope_era5_6]
slopes_merra2 = [slope_merra2_1, slope_merra2_2, slope_merra2_3, slope_merra2_4, slope_merra2_5, slope_merra2_6]
slopes_gldas = [slope_gldas_1, slope_gldas_2, slope_gldas_3, slope_gldas_4, slope_gldas_5, slope_gldas_6]
slopes_jra55 = [slope1, slope2, slope3, slope4, slope5, slope6]  # JRA55数据集
labels = ['Total', '10d HP', '10-30d BP', '30-90d BP', '90d-1y BP', '1y LP']
x = np.arange(len(labels))  # 标签位置
width = 0.3  # 柱宽
# 创建两个子图，1行2列
fig, axes = plt.subplots(1, 2, figsize=(14,7), sharey=True)
axes[0].axhline(y=0.000009, color='black', linestyle='--', linewidth=1)
# 第一个图：ERA5和MERRA2
bars1 = axes[0].bar(x - width/2, slopes_era5, width, label='ERA5', color='tab:blue')
bars3 = axes[0].bar(x + width/2, slopes_merra2, width, label='MERRA2', color='tab:green')
axes[0].set_title('1982-2024', fontsize=16)
# xes[0].set_xlabel('Data Subset')
axes[0].set_ylabel('Linear Trend', fontsize=16)
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels, rotation=45, fontsize=12)  # 这里设置倾斜
axes[0].legend()
axes[0].grid(axis='y', linestyle='--', alpha=0.7)
# 在第一个图柱子上显示数值
def autolabel_ax(ax, bars):
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=9)
# autolabel_ax(axes[0], bars1)
# autolabel_ax(axes[0], bars3)
# 第二个图：GLDAS和JRA55
bars2 = axes[1].bar(x - width/2, slopes_gldas, width, label='GLDAS', color='tab:orange')
bars4 = axes[1].bar(x + width/2, slopes_jra55, width, label='JRA55', color='tab:red')
axes[1].set_title('1985-2014', fontsize=16)
# axes[1].set_xlabel('Data Subset')
axes[1].set_xticks(x)
axes[1].set_xticklabels(labels, rotation=45, fontsize=12)  # 这里设置倾斜
axes[1].axhline(y=0.000011, color='black', linestyle='--', linewidth=1)
axes[1].legend()
axes[1].grid(axis='y', linestyle='--', alpha=0.7)
# 在第二个图柱子上显示数值
# autolabel_ax(axes[1], bars2)
# autolabel_ax(axes[1], bars4)
# plt.suptitle('2002-2023年各数据集每年天数线性趋势斜率比较', fontsize=16)
plt.savefig('/home/gis/lxh/结果图/Fig2a_b.png', dpi=300)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()


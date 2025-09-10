import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
def assign_years(total_days, start_year, years):
    days_per_year = total_days // years
    remainder = total_days % years
    years_list = []
    for y in range(years):
        count = days_per_year + (1 if y < remainder else 0)
        years_list.extend([start_year + y] * count)
    return np.array(years_list)
def process_data(file_path, start_year, years):
    data = pd.read_csv(file_path)
    total_days = len(data)
    year_indices = assign_years(total_days, start_year, years)
    data['year'] = year_indices
    yearly_avg = data.groupby('year')['prediction'].mean()
    return yearly_avg
def linear_trend(yearly_avg):
    X = yearly_avg.index.values.reshape(-1, 1)
    y = yearly_avg.values
    model = LinearRegression()
    model.fit(X, y)
    slope = model.coef_[0]
    intercept = model.intercept_
    return slope, intercept
def process_gimms(file_path, start_year=1982, end_year=2020):
    gimms_raw = pd.read_csv(file_path)
    expected_years = list(range(start_year, end_year + 1))
    if len(gimms_raw) > len(expected_years):
        gimms_raw = gimms_raw.iloc[:len(expected_years)]
    elif len(gimms_raw) < len(expected_years):
        raise ValueError(f"GIMMS数据行数({len(gimms_raw)})少于预期年份数({len(expected_years)})，请检查数据文件。")
    gimms_raw['year'] = expected_years
    yearly_avg_gimms = gimms_raw.set_index('year')['GIMMS']
    return yearly_avg_gimms
# 各数据集起始年和年份数
datasets_info = {
    'ERA5': {'file': '/mnt/hdb/LXH/Jieguo/Fig1/TAI_ERA5_365.csv', 'start_year': 1982, 'years': 43},
    'MERRA': {'file': '/mnt/hdb/LXH/Jieguo/Fig1/TAI_MERRA_365.csv', 'start_year': 1980, 'years': 45},
    'JPARR': {'file': '/mnt/hdb/LXH/Jieguo/Fig1/TAI_JPARR_365.csv', 'start_year': 1985, 'years': 39},
    'GLDAS': {'file': '/mnt/hdb/LXH/Jieguo/Fig1/TAI_GLDAS_365.csv', 'start_year': 1985, 'years': 30},
}
# 处理各数据集
yearly_avgs = {}
for name, info in datasets_info.items():
    yearly_avgs[name] = process_data(info['file'], info['start_year'], info['years'])
# 处理GIMMS数据，固定1982-2020年
yearly_avgs['GIMMS'] = process_gimms('/mnt/hdb/LXH/Jieguo/Fig1/GIMMS.csv', 1982, 2020)
# 定义想计算趋势的时间段，格式：{数据集名称: (start_year, end_year)}
trend_periods = {
    'ERA5': (2004, 2020),
    'MERRA': (2004, 2020),
    'JPARR': (1990, 2015),
    'GLDAS': (1985, 2015),
    'GIMMS': (2004, 2020)
}
print("各数据集指定时间段年均值线性趋势（斜率和截距）：")
for name, (start_year, end_year) in trend_periods.items():
    series = yearly_avgs.get(name)
    if series is None:
        print(f"{name} 数据不存在，跳过。")
        continue
    # 选取指定时间段的数据
    series_period = series.loc[(series.index >= start_year) & (series.index <= end_year)]
    if len(series_period) < 2:
        print(f"{name} 在 {start_year}-{end_year} 年间数据点不足，无法计算趋势。")
        continue
    slope, intercept = linear_trend(series_period)
    print(f"{name} {start_year}-{end_year} 斜率 = {slope:.6f}, 截距 = {intercept:.6f}")
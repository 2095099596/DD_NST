import os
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
def standardize_all_data(data, daily_mean, overall_std):
    data['day_of_year'] = data.groupby('year').cumcount() + 1
    data['prediction_std'] = data['mean_value'] - data['day_of_year'].map(daily_mean)
    data['prediction_std'] = data['prediction_std'] / overall_std
    return data
def calc_linear_trend(df):
    X = df.index.values.reshape(-1, 1)
    y = df.values
    model = LinearRegression()
    model.fit(X, y)
    return model.coef_[0]
def calc_trends_by_window(df, window):
    if len(df) < window:
        return {}
    start_year = df.index.min()
    end_year = df.index.max()
    trends = {}
    for start in range(start_year, end_year - window + 2):
        end = start + window - 1
        segment = df.loc[start:end]
        if len(segment) == window:
            slope = calc_linear_trend(segment)
            trends[f"{start}-{end}"] = slope
    return trends
def process_single_file(file_path):
    data = pd.read_csv(file_path)
    total_days = len(data)
    start_year = 1850
    years = 165
    data['year'] = assign_years(total_days, start_year, years)

    file_path1 = '/mnt/hdb/LXH/Jieguo/TLAI_daily_mean_std_1850_2014.csv'
    data1 = pd.read_csv(file_path1)
    # 假设数据长度和年份对应关系
    total_days1 = len(data1)
    start_year1 = 1850
    years1 = 165  # 1982 + 43 = 2024
    # 赋年份
    data1['year'] = assign_years(total_days1, start_year1, years1)
    # 选取1985-2014年数据
    data_selected1 = data1[(data1['year'] >= 1850) & (data1['year'] <= 2010)].copy()
    data_selected1['day_of_year'] = data_selected1.groupby('year').cumcount() + 1
    daily_mean1 = data_selected1.groupby('day_of_year')['mean_value'].mean()
    overall_std1 = data_selected1['mean_value'].std()


    # 选取1880-1980年数据计算日均值和整体std
    # data_selected = data[(data['year'] >= 1850) & (data['year'] <= 2014)].copy()
    # data_selected['day_of_year'] = data_selected.groupby('year').cumcount() + 1
    # daily_mean = data_selected.groupby('day_of_year')['mean_value'].mean()
    # overall_std = data_selected['mean_value'].std()
    data = standardize_all_data(data, daily_mean1, overall_std1)
    threshold = data_selected1['mean_value'].quantile(0.95)
    data['day_of_year'] = data.groupby('year').cumcount() + 1
    data['is_extreme'] = data['mean_value'] > threshold
    em_days_per_year = data.groupby('year')['is_extreme'].sum()
    fractional_em_days_1850_1950 = em_days_per_year.loc[(em_days_per_year.index >= 1850) & (em_days_per_year.index <= 1950)]
    # 计算极端天数趋势的95百分位数（40年和30年窗口）
    trends_40_em = calc_trends_by_window(fractional_em_days_1850_1950, 40)
    trends_30_em = calc_trends_by_window(fractional_em_days_1850_1950, 30)
    percentile_95_40_EM_day = np.percentile(list(trends_40_em.values()) if trends_40_em else [np.nan], 95)
    percentile_95_30_EM_day = np.percentile(list(trends_30_em.values()) if trends_30_em else [np.nan], 95)
    # 计算标准化值趋势，先按年均值聚合
    data_1850_1950 = data[(data['year'] >= 1850) & (data['year'] <= 1950)]

    trends_40 = calc_trends_by_window(data_1850_1950['prediction_std'], 40 * 365)
    # 计算30年趋势
    trends_30 = calc_trends_by_window(data_1850_1950['prediction_std'], 30 * 365)

    percentile_95_40_LAI_trend = np.percentile(list(trends_40.values()), 95)
    percentile_95_30_LAI_trend = np.percentile(list(trends_30.values()), 95)

    p2_5 = data_1850_1950['prediction_std'].quantile(0.025)
    p97_5 = data_1850_1950['prediction_std'].quantile(0.975)
    exceed_p97_5 = fractional_em_days_1850_1950 > p97_5
    max_days_exceed = (fractional_em_days_1850_1950[exceed_p97_5] * 365).max() if exceed_p97_5.any() else np.nan
    fractional_em_days_975 = (fractional_em_days_1850_1950 / 365).quantile(0.975)
    return {
        'trends_40': percentile_95_40_EM_day,
        'trends_30': percentile_95_30_EM_day,
        'trends_40_std': percentile_95_40_LAI_trend,
        'trends_30_std': percentile_95_30_LAI_trend,
        'p2_5': p2_5,
        'p97_5': p97_5,
        'max_days_exceed': max_days_exceed,
        'fractional_em_days_975': fractional_em_days_975
    }
def average_trends(trends_list):
    # 这里所有指标都是数值，直接求均值即可
    avg_results = {}
    avg_results['trends_40'] = np.nanmean([d.get('trends_40', np.nan) for d in trends_list])
    avg_results['trends_30'] = np.nanmean([d.get('trends_30', np.nan) for d in trends_list])
    avg_results['trends_40_std'] = np.nanmean([d.get('trends_40_std', np.nan) for d in trends_list])
    avg_results['trends_30_std'] = np.nanmean([d.get('trends_30_std', np.nan) for d in trends_list])
    avg_results['p2_5'] = np.nanmean([d.get('p2_5', np.nan) for d in trends_list])
    avg_results['p97_5'] = np.nanmean([d.get('p97_5', np.nan) for d in trends_list])
    avg_results['max_days_exceed'] = np.nanmean([d.get('max_days_exceed', np.nan) for d in trends_list])
    avg_results['fractional_em_days_975'] = np.nanmean([d.get('fractional_em_days_975', np.nan) for d in trends_list])
    return avg_results
def main():
    folder = '/mnt/hdb/LXH/Jieguo/individual_results/'  # 你的csv文件夹路径
    files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.csv')]
    print(f"找到 {len(files)} 个csv文件")
    all_results = []
    for f in files:
        print(f"处理文件: {f}")
        res = process_single_file(f)
        print(res)
        all_results.append(res)
    avg_res = average_trends(all_results)
    print("所有文件趋势均值结果：")
    print(f"40年窗口极端天数趋势95百分位均值: {avg_res['trends_40']:.6f}")
    print(f"30年窗口极端天数趋势95百分位均值: {avg_res['trends_30']:.6f}")
    print(f"40年窗口标准化值趋势95百分位均值: {avg_res['trends_40_std']:.6f}")
    print(f"30年窗口标准化值趋势95百分位均值: {avg_res['trends_30_std']:.6f}")
    print(f"2.5百分位均值: {avg_res['p2_5']:.6f}")
    print(f"97.5百分位均值: {avg_res['p97_5']:.6f}")
    # print(f"超过97.5百分位年份极端天数最大值均值: {avg_res['max_days_exceed']:.2f}")
    print(f"fractional_em_days_1850_1950除以365的97.5百分位均值: {avg_res['fractional_em_days_975']:.6f}")
if __name__ == "__main__":
    main()
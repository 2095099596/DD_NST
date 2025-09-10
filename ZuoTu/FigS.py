
import pandas as pd
import matplotlib.pyplot as plt


import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import linregress
# 读取Excel文件
file_path = '/mnt/hdb/LXH/Jieguo/Fig2/TAS与TSL对检测的影响差异.xlsx'  # 替换为你的文件路径
df = pd.read_excel(file_path)
# 生成频率为“年”的时间序列
N = len(df)
start_date = '1981-01-01'  # 起始年份，可以修改
date_range = pd.date_range(start=start_date, periods=N, freq='Y')
df['Date'] = date_range
# 取出需要归一化的两列
data_normalized = df[['wuTAS', 'wuTSL']]
# 归一化
# scaler = MinMaxScaler()
# data_normalized = scaler.fit_transform(data_to_normalize)
data_normalized = data_normalized
# 转换为DataFrame，方便绘图
df_normalized = pd.DataFrame(data_normalized, columns=['wuTAS', 'wuTSL'])
df_normalized['Date'] = df['Date']
# 将时间转换为数值（年份）用于回归
df_normalized['Year'] = df_normalized['Date'].dt.year
# 计算wuTAS的趋势
slope_tas, intercept_tas, r_value_tas, p_value_tas, std_err_tas = linregress(df_normalized['Year'], df_normalized['wuTAS'])
print(f"wuTAS 趋势斜率: {slope_tas:.4f}, p-value: {p_value_tas:.4e}")
# 计算wuTSL的趋势
slope_tsl, intercept_tsl, r_value_tsl, p_value_tsl, std_err_tsl = linregress(df_normalized['Year'], df_normalized['wuTSL'])
print(f"wuTSL 趋势斜率: {slope_tsl:.4f}, p-value: {p_value_tsl:.4e}")
# 绘制折线图及趋势线
plt.figure(figsize=(12, 5))
plt.plot(df_normalized['Date'], df_normalized['wuTAS'], label='wuTAS (Normalized)')
plt.plot(df_normalized['Date'], df_normalized['wuTSL'], label='wuTSL (Normalized)')
# 画趋势线
plt.plot(df_normalized['Date'], intercept_tas + slope_tas * df_normalized['Year'], 'r--', label='Trend wuTAS')
plt.plot(df_normalized['Date'], intercept_tsl + slope_tsl * df_normalized['Year'], 'g--', label='Trend wuTSL')
plt.xlabel('Date')
plt.ylabel('Normalized Value')
plt.title('Normalized Yearly Time Series and Trends of wuTAS and wuTSL')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
'''

Fig2

'''
import xarray as xr
import numpy as np
from scipy.stats import linregress
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
def zero_4d_based_on_a2(a_4d, b_4d):
    """
    适用于 numpy ndarray 或 xarray.DataArray 的四维矩阵操作
    """
    assert a_4d.shape == b_4d.shape, "形状必须一致"
    mask = (a_4d == 0)
    if isinstance(b_4d, xr.DataArray):
        b_4d = b_4d.where(~mask, 0)
    else:
        b_4d[mask] = 0
    return b_4d
# 读取第一个NetCDF文件
ds = xr.open_dataset('/mnt/hdb/LXH/Jieguo/Fig2/Merra2_tsl_45.nc')
Merra2_inputs2 = ds['inputs2'][2 * 365:, :, :]

file_path1 = '/mnt/hdb/LXH/Jieguo/Fig2/Occlusion_ERA5_wuTAS_77.nc'
ds1 = xr.open_dataset(file_path1)
output1 = ds1['output']  # 维度 (time, height, width)
# 读取第二个NetCDF文件
file_path2 = '/mnt/hdb/LXH/Jieguo/Fig2/Occlusion_ERA5_wuTSL_77.nc'
ds2 = xr.open_dataset(file_path2)
output2 = ds2['output']  # 维度 (time, height, width)

output1 = zero_4d_based_on_a2(Merra2_inputs2.data, output1)
output2 = zero_4d_based_on_a2(Merra2_inputs2.data, output2)
# 时间坐标，假设等间隔，用整数索引代替
time1 = np.arange(output1.sizes['time'])
time2 = np.arange(output2.sizes['time'])
# 定义计算线性趋势的函数
def calc_trend(y, time):
    slope, _, _, _, _ = linregress(time, y)
    return slope
# 计算第一个数据集的趋势
trend1 = xr.apply_ufunc(
    lambda y: calc_trend(y, time1),
    output1,
    input_core_dims=[['time']],
    vectorize=True,
    dask='parallelized',
    output_dtypes=[float]
)
# 计算第二个数据集的趋势
trend2 = xr.apply_ufunc(
    lambda y: calc_trend(y, time2),
    output2,
    input_core_dims=[['time']],
    vectorize=True,
    dask='parallelized',
    output_dtypes=[float]
)
# 计算两个趋势的平
trend = trend2
vmin = -3e-7 # 颜色条最小值
vmax = 3e-7  # 颜色条最大值
levels = np.linspace(vmin, vmax, 15)
# 重命名维度，方便赋予经纬度坐标
trend = trend.rename({'height': 'lat', 'width': 'lon'})
# 创建经纬度坐标（根据你的数据范围和分辨率）
lat = np.linspace(-60, 75, trend.sizes['lat'])
lon = np.linspace(0, 360, trend.sizes['lon'])
# 赋予坐标
trend = trend.assign_coords(lat=lat, lon=lon)
fig = plt.figure(figsize=(14, 7))
ax = plt.axes(projection=ccrs.PlateCarree(central_longitude=180))
ax.set_extent([0, 360, -60, 75], crs=ccrs.PlateCarree())
# 绘制等值线轮廓线（黑色线条），linewidths设置为0.5或更大，0会看不到线
contour = ax.contour(
    trend['lon'], trend['lat'], trend,
    levels=levels,
    colors='black',
    linewidths=0,
    transform=ccrs.PlateCarree()
)
# 等值线填充，固定颜色范围，extend='both'显示超出范围颜色
contourf = ax.contourf(
    trend['lon'], trend['lat'], trend,
    levels=levels,
    cmap='RdBu_r',
    vmin=vmin,
    vmax=vmax,
    extend='both',
    transform=ccrs.PlateCarree()
)
# 添加陆地和海岸线
ax.add_feature(cfeature.LAND, facecolor='lightgray')
ax.add_feature(cfeature.COASTLINE)
# 添加网格线和标签
gl = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
gl.top_labels = False
gl.right_labels = False
# 添加颜色条，extend='both'会在颜色条两端显示箭头，提示有超出范围数据
# cbar = plt.colorbar(contourf, ax=ax, orientation='vertical', pad=0.01, aspect=20)
# cbar.set_label('Trend (slope)')
cbar = plt.colorbar(
    contourf,
    ax=ax,
    orientation='horizontal',  # 水平放置
    pad=0.1,                   # 颜色条与图像的间距，可根据需要调整
    aspect=60,                 # 颜色条的长宽比，数值越大颜色条越长
    shrink=0.9                 # 缩放颜色条大小
)
cbar.set_label('Linear trend of occlusion sensitivity',fontsize=16)
# plt.title('Vector-like Contour Visualization of Average Linear Trend')

import matplotlib.patches as mpatches
'''
框1
'''
# 指定经纬度范围
# lon_min, lon_max = 3, 46
# lat_min, lat_max = -3, 14
# # 创建矩形框，左下角为 (lon_min, lat_min)，宽度和高度分别是经度和纬度跨度
# rect = mpatches.Rectangle(
#     (lon_min, lat_min),
#     lon_max - lon_min,
#     lat_max - lat_min,
#     linewidth=2,
#     edgecolor='black',
#     facecolor='none',
#     transform=ccrs.PlateCarree()  # 这里指定坐标系为 PlateCarree（经纬度）
# )
# # 添加到地图上
# ax.add_patch(rect)

'''
框2
'''

# import matplotlib.patches as mpatches
# # 指定经纬度范围
# lon_min, lon_max = 298, 325
# lat_min, lat_max = -22, 5
# # 创建矩形框，左下角为 (lon_min, lat_min)，宽度和高度分别是经度和纬度跨度
# rect = mpatches.Rectangle(
#     (lon_min, lat_min),
#     lon_max - lon_min,
#     lat_max - lat_min,
#     linewidth=2,
#     edgecolor='red',
#     facecolor='none',
#     transform=ccrs.PlateCarree()  # 这里指定坐标系为 PlateCarree（经纬度）
# )
# # 添加到地图上
# ax.add_patch(rect)

'''
框3
'''

lon_min, lon_max = 40, 86
lat_min, lat_max = 65, 75
# 创建矩形框，左下角为 (lon_min, lat_min)，宽度和高度分别是经度和纬度跨度
rect = mpatches.Rectangle(
    (lon_min, lat_min),
    lon_max - lon_min,
    lat_max - lat_min,
    linewidth=2,
    edgecolor='black',
    facecolor='none',
    transform=ccrs.PlateCarree()  # 这里指定坐标系为 PlateCarree（经纬度）
)
# 添加到地图上
ax.add_patch(rect)

'''
框4
'''

lon_min, lon_max = 135, 210
lat_min, lat_max = 60, 75
# 创建矩形框，左下角为 (lon_min, lat_min)，宽度和高度分别是经度和纬度跨度
rect = mpatches.Rectangle(
    (lon_min, lat_min),
    lon_max - lon_min,
    lat_max - lat_min,
    linewidth=2,
    edgecolor='black',
    facecolor='none',
    transform=ccrs.PlateCarree()  # 这里指定坐标系为 PlateCarree（经纬度）
)
# 添加到地图上
ax.add_patch(rect)

'''
框5
'''

lon_min, lon_max = 100, 120
lat_min, lat_max = 65, 75
# 创建矩形框，左下角为 (lon_min, lat_min)，宽度和高度分别是经度和纬度跨度
rect = mpatches.Rectangle(
    (lon_min, lat_min),
    lon_max - lon_min,
    lat_max - lat_min,
    linewidth=2,
    edgecolor='black',
    facecolor='none',
    transform=ccrs.PlateCarree()  # 这里指定坐标系为 PlateCarree（经纬度）
)
# 添加到地图上
ax.add_patch(rect)

'''
框6
'''

lon_min, lon_max = 230, 305
lat_min, lat_max = 50, 75
# 创建矩形框，左下角为 (lon_min, lat_min)，宽度和高度分别是经度和纬度跨度
rect = mpatches.Rectangle(
    (lon_min, lat_min),
    lon_max - lon_min,
    lat_max - lat_min,
    linewidth=2,
    edgecolor='black',
    facecolor='none',
    transform=ccrs.PlateCarree()  # 这里指定坐标系为 PlateCarree（经纬度）
)
# 添加到地图上
ax.add_patch(rect)

'''
框7
'''

# lon_min, lon_max = 310, 350
# lat_min, lat_max = 60, 75
# # 创建矩形框，左下角为 (lon_min, lat_min)，宽度和高度分别是经度和纬度跨度
# rect = mpatches.Rectangle(
#     (lon_min, lat_min),
#     lon_max - lon_min,
#     lat_max - lat_min,
#     linewidth=2,
#     edgecolor='red',
#     facecolor='none',
#     transform=ccrs.PlateCarree()  # 这里指定坐标系为 PlateCarree（经纬度）
# )
# # 添加到地图上
# ax.add_patch(rect)

plt.savefig('/home/gis/lxh/结果图/FigS3b.png', dpi=300)
plt.show()


'''
FigS2

'''
# import xarray as xr
# import numpy as np
# from scipy.stats import linregress, t as t_dist
# import matplotlib.pyplot as plt
# import cartopy.crs as ccrs
# import cartopy.feature as cfeature
# # 读取第一个NetCDF文件
# file_path1 = '/mnt/hdb/LXH/Jieguo/Fig2/Era5_tas.nc'
# ds1 = xr.open_dataset(file_path1)
# output1 = ds1['output']  # 维度 (time, height, width)
# # 读取第二个NetCDF文件
# file_path2 = '/mnt/hdb/LXH/Jieguo/Fig2/Era5_tsl.nc'
# ds2 = xr.open_dataset(file_path2)
# output2 = ds2['output']  # 维度 (time, height, width)
# # 时间坐标，假设等间隔，用整数索引代替
# time1 = np.arange(output1.sizes['time'])
# time2 = np.arange(output2.sizes['time'])
# # 计算趋势、p值和标准误差的函数
# def calc_slope_pvalue_stderr(y, time):
#     mask = np.isfinite(y)
#     if np.sum(mask) < 3:  # 至少3个点才能计算标准误差
#         return np.nan, np.nan, np.nan
#     slope, intercept, r_value, p_value, std_err = linregress(time[mask], y[mask])
#     return slope, p_value, std_err
# def apply_trend_pvalue_stderr(ds, time):
#     def func(y):
#         slope, pval, stderr = calc_slope_pvalue_stderr(y, time)
#         return np.array([slope, pval, stderr])
#     result = xr.apply_ufunc(
#         func,
#         ds,
#         input_core_dims=[['time']],
#         output_core_dims=[['stat']],
#         vectorize=True,
#         dask='parallelized',
#         dask_gufunc_kwargs={'output_sizes': {'stat': 3}},
#         output_dtypes=[float]
#     )
#     slope = result.sel(stat=0)
#     pvalue = result.sel(stat=1)
#     stderr = result.sel(stat=2)
#     return slope, pvalue, stderr
# # 计算趋势、p值和标准误差
# slope1, pvalue1, stderr1 = apply_trend_pvalue_stderr(output1, time1)
# slope2, pvalue2, stderr2 = apply_trend_pvalue_stderr(output2, time2)
# # 计算平均趋势和平均标准误差（简单平均）
# trend = slope2
# stderr = stderr2
# # 重命名维度为 lat 和 lon
# trend = trend.rename({'height': 'lat', 'width': 'lon'})
# stderr = stderr.rename({'height': 'lat', 'width': 'lon'})
# # 自由度 = 时间点数 - 2，取两个数据集时间点数的最小值
# df = len(time2)
# # 计算t统计量
# t_stat = trend / stderr
# # 查找t分布临界值（双侧检验，95%置信水平）
# t_crit = t_dist.ppf(1 - 0.01, df)
# # 判断显著性
# significant_mask = np.abs(t_stat) > t_crit
# # 创建经纬度坐标（根据你的数据范围和分辨率）
# lat = np.linspace(-60, 75, trend.sizes['lat'])
# lon = np.linspace(0, 360, trend.sizes['lon'])
# # 赋予坐标
# trend = trend.assign_coords(lat=lat, lon=lon)
# stderr = stderr.assign_coords(lat=lat, lon=lon)
# significant_mask = xr.DataArray(significant_mask, coords=trend.coords, dims=trend.dims)
# # 绘图
# fig, axs = plt.subplots(1, 2, figsize=(18, 7), subplot_kw={'projection': ccrs.PlateCarree(central_longitude=180)})
# # 1. 绘制趋势（只显示显著区域）
# ax = axs[0]
# ax.set_extent([0, 360, -60, 75], crs=ccrs.PlateCarree())
# levels = 15
# cf1 = ax.contourf(
#     lon, lat, trend.where(significant_mask),
#     levels=levels,
#     cmap='RdBu_r',
#     transform=ccrs.PlateCarree()
# )
# contour1 = ax.contour(
#     lon, lat, trend.where(significant_mask),
#     levels=levels,
#     colors='black',
#     linewidths=0.5,
#     transform=ccrs.PlateCarree()
# )
# ax.add_feature(cfeature.LAND, facecolor='lightgray')
# ax.add_feature(cfeature.COASTLINE)
# gl1 = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
# gl1.top_labels = False
# gl1.right_labels = False
# cbar1 = plt.colorbar(cf1, ax=ax, orientation='vertical', pad=0.02, aspect=30)
# cbar1.set_label('Trend (slope)')
# ax.set_title('Significant Linear Trend (95% confidence)')
# # 2. 绘制t统计量及显著性边界
# ax = axs[1]
# ax.set_extent([0, 360, -60, 75], crs=ccrs.PlateCarree())
# levels_t = np.linspace(-np.nanmax(np.abs(t_stat)), np.nanmax(np.abs(t_stat)), 21)
# cf2 = ax.contourf(
#     lon, lat, t_stat,
#     levels=levels_t,
#     cmap='bwr',
#     transform=ccrs.PlateCarree()
# )
# # 显著性边界
# sig_mask_int = significant_mask.astype(int)
# sig_contour = ax.contour(
#     lon, lat, sig_mask_int,
#     levels=[0.5],
#     colors='black',
#     linewidths=0.5,
#     linestyles='--',
#     transform=ccrs.PlateCarree()
# )
# ax.add_feature(cfeature.LAND, facecolor='lightgray')
# ax.add_feature(cfeature.COASTLINE)
# gl2 = ax.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False)
# gl2.top_labels = False
# gl2.right_labels = False
# cbar2 = plt.colorbar(cf2, ax=ax, orientation='vertical', pad=0.02, aspect=30)
# cbar2.set_label('t-statistic')
# ax.set_title('t-statistic of Trend')
# plt.suptitle('Linear Trend and Significance (95% confidence by t-test)')
# plt.tight_layout(rect=[0, 0, 1, 0.95])
# plt.show()



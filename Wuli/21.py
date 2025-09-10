
import xarray as xr
# 定义文件路径
file_path = '/mnt/hdb/LXH/ERA5/1983/data_stream-oper_stepType-accum.nc'
file_path2 = '/mnt/hdb/LXH/ERA5/1983/1983-instant.nc'

# 读取 NetCDF 文件
ds = xr.open_dataset(file_path2)
# 查看数据集信息
print(ds)
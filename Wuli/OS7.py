import xarray as xr
import numpy as np
# 读取NetCDF文件

dat = np.zeros((1,25915,55,160))
occlusion = np.ma.masked_equal(ds['output'], 0)
msk = occlusion.mask
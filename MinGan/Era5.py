import xarray as xr
import os
import torch
import torch.nn as nn
import os
import csv  # 新增
import torch
import numpy as np
import matplotlib.pyplot as plt  # 用于可视化
from datetime import datetime  # 之前缺失的
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import DataLoader, SubsetRandomSampler
import torch.optim as optim

from Dataset1 import MultiFileBatchDataset,MultiFileBatchDatasetGLDAS
from Combined import Combined_Dataset3,zero_4d_based_on_a2,custom_collate_fn,Combined_Dataset2,Combined_Dataset1
from Net import MyModel11,MyModel9,MyModel13,MyModel14,MyModel20_1

import os
import xarray as xr
import torch
import pandas as pd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


# for i in test_combined_dataset:
#     print(i)
from scipy.signal import butter, filtfilt
from lanczos import lanczos,butter_lowpass,butter_bandpass,butter_highpass

def validate_model():
    # 1. 初始化配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    radius = 3 # 5x5区域半径
    output_list = []  # 用于存储每个样本的二维输出矩阵
    # 3. 初始化模型
    xdim, ydim, cdim = 72, 144, 2  # 替换为你的实际输入维度
    model = MyModel20_1(xdim, ydim, cdim).to(device)
    # 4. 加载最佳模型权重
    checkpoint_path = '/home/gis/lxh/Model/Adam26/Model_epoch_1.pth'  # 替换为你要验证的模型路  径
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file {checkpoint_path} not found!")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    start_epoch = checkpoint['epoch']

    # 处理可能的键名不匹配
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:  # 直接加载如果文件只有模型参数
        model.load_state_dict(checkpoint)
    model.eval()  # 设置为评估模式

    inputs1_means = []
    inputs2_means = []

    ds = xr.open_dataset('/mnt/hdb/LXH/Jieguo/Fig2/Merra2_tas_45.nc')
    Merra2_inputs1 = ds['inputs1'][2 * 365:, :, :]

    ds = xr.open_dataset('/mnt/hdb/LXH/Jieguo/Fig2/Merra2_tsl_45.nc')
    Merra2_inputs2 = ds['inputs2'][2 * 365:, :, :]


    ds = xr.open_dataset('/mnt/hdb/LXH/Jieguo/Fig2/Era5_tas_43.nc')
    Era5_inputs1 = ds['inputs1'][:, :, :]

    ds = xr.open_dataset('/mnt/hdb/LXH/Jieguo/Fig2/Era5_tsl_43.nc')
    Era5_inputs2 = ds['inputs2'][:, :, :]

    Merra2_inputs1 = zero_4d_based_on_a2(Merra2_inputs2.data, Merra2_inputs1)

    Era5_inputs1 = zero_4d_based_on_a2(Merra2_inputs2.data, Era5_inputs1)
    Era5_inputs2 = zero_4d_based_on_a2(Merra2_inputs2.data, Era5_inputs2)


    print(Era5_inputs1.shape)



    all_inputs1 = []
    all_inputs2 = []

    # for inputs1, inputs2 in train_loader:
    #     all_inputs1.append(inputs1)
    #     all_inputs2.append(inputs2)
    # all_inputs1 = torch.cat(all_inputs1, dim=0)
    # all_inputs2 = torch.cat(all_inputs2, dim=0)
    # Era5_inputs1 = all_inputs1.reshape(-1, 72, 144).cpu().numpy()  # 3*365=1095
    # all_inputs_2 = all_inputs2.reshape(-1, 72, 144).cpu().numpy()  # 3*365=1095

    fs = 1.0  # 采样频率，1次/天
    cutoff = 1 / 365  # 截止频率，约0.00274 次/天
    b, a = butter_lowpass(cutoff, fs, order=4)
    # all_inputs1 = filtfilt(b, a, Era5_inputs1, axis=0)
    # all_inputs2 = filtfilt(b, a, Era5_inputs2, axis=0)

    # all_inputs1 = torch.from_numpy(Era5_inputs1)
    # all_inputs2 = torch.from_numpy(Era5_inputs1).to(device)
    all_inputs1_tensor = torch.from_numpy(Era5_inputs1.values).float().to(device) # 或者 .to_numpy()
    all_inputs2_tensor = torch.from_numpy(Era5_inputs2.values).float().to(device)
    # inputs = torch.cat([all_inputs1_tensor, all_inputs2_tensor], dim=1)
    all_inputs1 = all_inputs1_tensor.unsqueeze(1)
    all_inputs2 = all_inputs2_tensor.unsqueeze(1)
    print(all_inputs1.mean())
    print(all_inputs2.mean())
    inputs = torch.cat([all_inputs1, all_inputs2], dim=1).float()
    batch_size = 365
    outputs3 = []
    model.eval()
    with torch.no_grad():
        for j in range(0, inputs.shape[0], batch_size):
            inputs_ = inputs[j:j + batch_size]
            print(inputs_.shape)
            output_ = model(inputs_)
            output_ = output_
            original_tensor = inputs_.clone()
            height, width = inputs_.shape[2], inputs_.shape[3]
            output_matrix = torch.zeros(365, height, width)

            for y in range(height):
                for x in range(width):
                    if inputs_[0,1, y, x] == 0:
                        output_matrix[:, y, x] = 0
                        # output_matrix[y, x] = 0
                        continue
                    y_start = max(y - radius, 0)
                    y_end = min(y + radius + 1, height)
                    x_start = max(x - radius, 0)
                    x_end = min(x + radius + 1, width)

                    inputs_[:, :, y_start:y_end, x_start:x_end] = 0
                    output_value = model(inputs_)
                    output = output_ - output_value
                    print(output.mean())
                    output = output.squeeze(dim=1).detach().cpu()
                    output_matrix[:, y, x] = output
                    inputs_[:, :, y_start:y_end, x_start:x_end] = original_tensor[:, :, y_start:y_end,
                                                                 x_start:x_end]
            output_list.append(output_matrix)



    import numpy as np
    from netCDF4 import Dataset
    # 假设 output_tensor 是你的三维 PyTorch 张量
    # 先转成 numpy 数组
    output_np = np.stack(output_list)  # 默认在 axis=0 上堆叠
    print(output_np.shape)
    output_np = output_np.reshape(-1, 72, 144)
    print(output_np.shape)
    num_samples, height, width = output_np.shape
    # 创建 NetCDF 文件
    ncfile = Dataset('/mnt/hdb/LXH/Jieguo/Fig2/ERA5_77.nc', mode='w', format='NETCDF4')
    # 创建维度
    ncfile.createDimension('time', num_samples)
    ncfile.createDimension('height', height)
    ncfile.createDimension('width', width)
    # 创建变量
    output_var = ncfile.createVariable('output', np.float32, ('time', 'height', 'width'))
    # 写入数据
    output_var[:, :, :] = output_np
    # 添加元数据（可选）
    output_var.units = 'arbitrary units'
    output_var.long_name = 'Masked output values'
    ncfile.description = 'Output tensor from masked inference'
    ncfile.source = 'Generated by PyTorch script'
    # 关闭文件，保存数据
    ncfile.close()
    print("保存完成")





# 运行验证
if __name__ == "__main__":
    validate_model()



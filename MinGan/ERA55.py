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

from Dataset1 import MultiFileBatchDataset,MultiFileBatchDatasetGLDAS,MultiFileBatchDatasetERA5
from Combined import Combined_Dataset3,zero_4d_based_on_a2,custom_collate_fn,Combined_Dataset2,Combined_Dataset1
from Net import MyModel11,MyModel9,MyModel13,MyModel14

import os
import xarray as xr
import torch
import pandas as pd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.chdir('/mnt/hdb/LXH/data/Era5/')

directory_path = '1985_1994_t2m'

# 获取目录下所有符合条件的文件路径
input_paths = [os.path.join(directory_path, filename)
                for filename in os.listdir(directory_path)
                if filename.endswith('.nc')]
input_paths.sort()
input_paths = input_paths
print(input_paths)
input_variable_name = 't2m'  # 变量名
input_batch_size = 64  # 批次大小


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
input_dataset1 = MultiFileBatchDatasetERA5(input_paths, input_variable_name, input_batch_size, device=device,
                                       apply_mean=False, mean_dims=(1, 2),replace_nan_with_zero=False,
                                       apply_interpolation=True, target_size=(72, 144),qie=qie,
                                       resample_daily=False,var_name='t2m',normalize_skt = True,
                                       window_size=365,
                                       time_last= False,del_run=True,replace_nan_with_zero_0 = True,
                                       skt_std = False,file_idx = 0,max = 0,num = [],
                                       test = False,test_GLDAS20  = False,GLDAS=False,ERA5=True)
# ——————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————
directory_path = '1985_1994_stl1'
# 获取目录下所有符合条件的文件路径
input_paths2 = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('.nc')]
input_paths2.sort()
input_paths2 = input_paths2
input_variable_name2 = 'stl1'  # 变量名
input_batch_size2 = 64  # 批次大小
# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
input_apply_mean = True  # 设置是否计算均值
qie = False
input_dataset2 = MultiFileBatchDatasetERA5(input_paths2, input_variable_name2, input_batch_size2, device=device,
                                       replace_nan_with_zero = False,
                                       apply_mean=False, mean_dims=(1, 2),apply_interpolation=True,
                                       target_size=(72, 144),qie=qie,replace_nan_with_zero_0 = True,
                                       resample_daily=False,var_name='stl1',window_size=365,
                                       normalize_slt = True,slt_std = False,del_run=True,
                                       time_last = False,file_idx = 0,max = 0,num = [], test = False,
                                       test_GLDAS20  = False,GLDAS = False,ERA5=True)
# ——————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————


test_combined_dataset = Combined_Dataset2(input_dataset1,input_dataset2)

train_loader = DataLoader(test_combined_dataset, batch_size=1)

# for i in test_combined_dataset:
#     print(i)
from scipy.signal import butter, filtfilt
from lanczos import lanczos,butter_lowpass,butter_bandpass,butter_highpass
def validate_model():
    # 1. 初始化配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    radius = 3  # 5x5区域半径
    output_list = []  # 用于存储每个样本的二维输出矩阵
    # 3. 初始化模型
    xdim, ydim, cdim = 72, 144, 2  # 替换为你的实际输入维度
    model = MyModel14(xdim, ydim, cdim).to(device)
    # 4. 加载最佳模型权重
    checkpoint_path = '/home/gis/lxh/Model/Adam21/Model_epoch_21.pth'  # 替换为你要验证的模型路  径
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
    all_inputs1 = []
    all_inputs2 = []
    for inputs1, inputs2 in train_loader:
        # print(inputs1.mean())
        # print(inputs2.mean())
        all_inputs1.append(inputs1)
        all_inputs2.append(inputs2)
    all_inputs1 = torch.cat(all_inputs1, dim=0)
    all_inputs2 = torch.cat(all_inputs2, dim=0)
    all_inputs_1 = all_inputs1.reshape(-1, 72, 144).cpu().numpy()  # 3*365=1095
    all_inputs_2 = all_inputs2.reshape(-1, 72, 144).cpu().numpy()  # 3*365=1095

    fs = 1.0  # 采样频率，1次/天
    cutoff = 1 / 365  # 截止频率，约0.00274 次/天
    b, a = butter_lowpass(cutoff, fs, order=4)
    all_inputs1 = filtfilt(b, a, all_inputs_1, axis=0)
    all_inputs2 = filtfilt(b, a, all_inputs_2, axis=0)

    all_inputs1 = torch.from_numpy(all_inputs1.copy()).to(device)
    all_inputs2 = torch.from_numpy(all_inputs2.copy()).to(device)

    all_inputs1 = all_inputs1.unsqueeze(1)
    all_inputs2 = all_inputs2.unsqueeze(1)
    print(all_inputs1.mean())
    print(all_inputs2.mean())
    inputs = torch.cat([all_inputs1, all_inputs2], dim=1).float()
    batch_size = 365
    outputs3 = []
    model.eval()
    with torch.no_grad():
        for j in range(0, inputs.shape[0], batch_size):
            inputs_ = inputs[j:j + batch_size]
            output_ = model(inputs_)
            output_ = output_
            original_tensor = inputs_.clone()
            height, width = inputs_.shape[2], inputs_.shape[3]
            output_matrix = torch.zeros(365, height, width)

            for y in range(height):
                for x in range(width):
                    if inputs_[0, 0, y, x] == 0:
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
    output_np = output_np.reshape(-1, 72, 144)
    num_samples, height, width = output_np.shape
    # 创建 NetCDF 文件
    ncfile = Dataset('/mnt/hdb/LXH/Jieguo/Fig2/Occlusion_ERA5_77.nc', mode='w', format='NETCDF4')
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



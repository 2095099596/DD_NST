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
from Net import MyModel11,MyModel9,MyModel13,MyModel14

import os
import xarray as xr
import torch
import pandas as pd

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.chdir('/mnt/hdb/LXH/data/GLDAS/')

directory_path = 'merged'

# 获取目录下所有符合条件的文件路径
input_paths = [os.path.join(directory_path, filename)
                for filename in os.listdir(directory_path)
                if filename.endswith('.nc')]
input_paths.sort()
input_paths = input_paths
print(input_paths)
input_variable_name = 'Tair_f_inst'  # 变量名
input_batch_size = 64  # 批次大小


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
input_dataset1 = MultiFileBatchDatasetGLDAS(input_paths, input_variable_name, input_batch_size, device=device,
                                       apply_mean=False, mean_dims=(1, 2),replace_nan_with_zero=False,
                                       apply_interpolation=True, target_size=(72, 144),qie=qie,
                                       resample_daily=False,var_name='Tair_f_inst',normalize_skt = True,
                                       window_size=365,
                                       time_last= False,del_run=True,replace_nan_with_zero_0 = True,
                                       skt_std = False,file_idx = 0,max = 0,num = [],
                                       test = False,test_GLDAS20  = False,GLDAS=True)

# ——————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————
directory_path = 'merged'
# 获取目录下所有符合条件的文件路径
input_paths2 = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('.nc')]
input_paths2.sort()
input_paths2 = input_paths2
input_variable_name2 = 'SoilTMP0_10cm_inst'  # 变量名
input_batch_size2 = 64  # 批次大小
# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
input_apply_mean = True  # 设置是否计算均值
qie = False
input_dataset2 = MultiFileBatchDatasetGLDAS(input_paths2, input_variable_name2, input_batch_size2, device=device,
                                       replace_nan_with_zero = False,
                                       apply_mean=False, mean_dims=(1, 2),apply_interpolation=True,
                                       target_size=(72, 144),qie=qie,replace_nan_with_zero_0 = True,
                                       resample_daily=False,var_name='SoilTMP0_10cm_inst',window_size=365,
                                       normalize_slt = True,slt_std = False,del_run=True,
                                       time_last = False,file_idx = 0,max = 0,num = [], test = False,
                                       test_GLDAS20  = False,GLDAS = True)
# ——————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————


test_combined_dataset = Combined_Dataset2(input_dataset1,input_dataset2)

train_loader = DataLoader(test_combined_dataset, batch_size=1)

# for i in test_combined_dataset:
#     print(i)


def validate_model():
    # 1. 初始化配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    radius = 3  # 2是5x5区域半径，3是7x7半径
    output_list = []  # 用于存储每个样本的二维输出矩阵
    # 3. 初始化模型
    xdim, ydim, cdim = 72, 144, 2  # 替换为你的实际输入维度
    model = MyModel14(xdim, ydim, cdim).to(device)
    # 4. 加载最佳模型权重
    checkpoint_path = '/home/gis/lxh/Model/Adam21/Model_epoch_12.pth'  # 替换为你要验证的模型路  径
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

    for inputs1,inputs2 in train_loader:
        # print('2')
        # 假设 input_tensor 形状为 [1, 1, 96, 144]
        inputs1, inputs2 = inputs1.to(device), inputs2.to(device)
        inputs = torch.stack([inputs1, inputs2], dim=2)

        mean1 = inputs1.mean().item()
        mean2 = inputs2.mean().item()
        inputs1_means.append(mean1)
        inputs2_means.append(mean2)

        # print(inputs.shape)
        inputs = inputs.view(-1, 2, 72, 144)  # 或使用 reshape


        output_ = model(inputs)
        output_ = output_.mean().item()  # 转换为 Python 标量
        # print(output_)
        original_tensor = inputs.clone()
        height, width = inputs.shape[2], inputs.shape[3]
        output_matrix = torch.zeros(height, width)

        for y in range(height):
            for x in range(width):
                if inputs[0, 0, y, x] == 0:
                    output_matrix[y, x] = 0
                    continue
                y_start = max(y - radius, 0)
                y_end = min(y + radius + 1, height)
                x_start = max(x - radius, 0)
                x_end = min(x + radius + 1, width)
                print(y_start, y_end, x_start, x_end)
                # 遮挡该区域
                # print(input_tensor[0, :, y_start:y_end, x_start:x_end])
                inputs[:, :, y_start:y_end, x_start:x_end] = 0
                # print(input_tensor[0, :, y_start:y_end, x_start:x_end])

                # 模型推理，示例用随机数代替
                # print(input_tensor.shape)

                output_value = model(inputs)
                output_value = output_value.mean().item()  # 转换为 Python 标量
                # print(output_)

                output = output_ - output_value
                print(output)
                output_matrix[y, x] = output
                # 恢复原始输入
                inputs[:, :, y_start:y_end, x_start:x_end] = original_tensor[:, :, y_start:y_end,
                                                                   x_start:x_end]
        output_list.append(output_matrix)

    import numpy as np
    from netCDF4 import Dataset
    # 假设 output_tensor 是你的三维 PyTorch 张量
    # 先转成 numpy 数组
    output_np = np.stack(output_list)  # 默认在 axis=0 上堆叠
    num_samples, height, width = output_np.shape
    # 创建 NetCDF 文件
    ncfile = Dataset('/home/gis/lxh/Model/Adam21/Occlusion_GLDAS_77.nc', mode='w', format='NETCDF4')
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



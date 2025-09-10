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

from Dataset1 import MultiFileBatchDataset,MultiFileBatchDatasetERA5
from Combined import Combined_Dataset3,zero_4d_based_on_a2,custom_collate_fn,Combined_Dataset2,Combined_Dataset1,Combined_Dataset9_
from Net import MyModel11,MyModel9,MyModel13,MyModel14,MyModel20
from scipy.signal import butter, filtfilt
import os
import xarray as xr
import torch
import pandas as pd
from lanczos import lanczos,butter_lowpass,butter_bandpass,butter_highpass

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.chdir('/mnt/hdb/LXH/ERA5/')

directory_path = '1'
# 获取目录下所有符合条件的文件路径
input_paths = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('instant.nc')]
input_paths.sort()
input_paths = input_paths[:]
print(input_paths)
input_variable_name = 't2m'  # 变量名
input_batch_size = 64  # 批次大小
# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
out_dataset1 = MultiFileBatchDatasetERA5(input_paths, input_variable_name, input_batch_size, device=device,
                                       apply_mean=False, mean_dims=(1, 2),replace_nan_with_zero=False,
                                       apply_interpolation=True, target_size=(72, 144),qie=qie,
                                       resample_daily=False,var_name='t2m',normalize_skt = True,
                                       window_size=365,
                                       time_last= False,del_run=True,replace_nan_with_zero_0 = True,
                                       skt_std = False,file_idx = 0,max = 0,num = [],
                                       test = False,test_GLDAS20  = False,GLDAS=False,ERA5=True)
# 创建自定义 Dataset
#dataset1 = MultiFileBatchDataset(file_paths, variable_name, batch_size, device=device)

directory_path = '1'

# 获取目录下所有符合条件的文件路径
input_paths2 = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('instant.nc')]
input_paths2.sort()
input_paths2 = input_paths2[0:]
print(input_paths2)
input_variable_name2 = 'stl1'  # 变量名
input_batch_size2 = 64  # 批次大小

# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
out_dataset2 = MultiFileBatchDatasetERA5(input_paths, input_variable_name, input_batch_size, device=device,
                                       apply_mean=True, mean_dims=(1, 2),replace_nan_with_zero=False,
                                       apply_interpolation=True, target_size=(72, 144),qie=qie,
                                       resample_daily=False,var_name='stl1',normalize_skt = True,
                                       window_size=365,
                                       time_last= False,del_run=True,replace_nan_with_zero_0 = True,
                                       skt_std = False,file_idx = 0,max = 0,num = [],
                                       test = False,test_GLDAS20  = False,GLDAS=False,ERA5=True)
#
# directory_path = 'LHFLX'
#
# # 获取目录下所有符合条件的文件路径
# input_paths2 = [os.path.join(directory_path, filename)
#                for filename in os.listdir(directory_path)
#                if filename.endswith('.nc')]
# input_paths2.sort()
# input_paths2 = input_paths2[4:76]
# print(input_paths2)
# input_variable_name2 = 'LHFLX'  # 变量名
# input_batch_size2 = 64  # 批次大小
#
# # 检查是否有可用的 GPU
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# qie = False
# input_dataset1 = MultiFileBatchDataset(input_paths2, input_variable_name2, input_batch_size2, device=device,
#                                        replace_nan_with_zero = False,
#                                        apply_mean=False, mean_dims=(1, 2),apply_interpolation=True,
#                                        target_size=(72, 144),qie=qie,replace_nan_with_zero_0 = True,
#                                        resample_daily=False,var_name='LHFLX',
#                                        normalize_lai = True,slt_std = False,
# #                                        time_last = True,file_idx = 0,max = 0,num = [])
# input_dataset1 = MultiFileBatchDatasetERA5(input_paths, input_variable_name, input_batch_size, device=device,
#                                        apply_mean=False, mean_dims=(1, 2),replace_nan_with_zero=False,
#                                        apply_interpolation=True, target_size=(72, 144),qie=qie,
#                                        resample_daily=False,var_name='t2m',normalize_skt = True,
#                                        window_size=365,
#                                        time_last= False,del_run=True,replace_nan_with_zero_0 = True,
#                                        skt_std = False,file_idx = 0,max = 0,num = [],
#                                        test = False,test_GLDAS20  = False,GLDAS=False,ERA5=True)
# directory_path = 'PRECC'
#
# # 获取目录下所有符合条件的文件路径
# input_paths2 = [os.path.join(directory_path, filename)
#                for filename in os.listdir(directory_path)
#                if filename.endswith('.nc')]
# input_paths2.sort()
# input_paths2 = input_paths2[4:76]
# print(input_paths2)
# input_variable_name2 = 'PRECC'  # 变量名
# input_batch_size2 = 64  # 批次大小
#
# # 检查是否有可用的 GPU
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# qie = False
# input_dataset2 = MultiFileBatchDataset(input_paths2, input_variable_name2, input_batch_size2, device=device,
#                                        replace_nan_with_zero = False,
#                                        apply_mean=False, mean_dims=(1, 2),apply_interpolation=True,
#                                        target_size=(72, 144),qie=qie,replace_nan_with_zero_0 = True,
#                                        resample_daily=False,var_name='TSOI_10CM',
#                                        normalize_lai = True,slt_std = False,
#                                        time_last = True,file_idx = 0,max = 0,num = [])
directory_path = '/mnt/hdb/LXH/ERA5/Q/'

# 获取目录下所有符合条件的文件路径
input_paths2 = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('.nc')]
input_paths2.sort()
input_paths2 = input_paths2[0:]
print(input_paths2)
input_variable_name2 = 'q'  # 变量名
input_batch_size2 = 64  # 批次大小

# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
input_dataset3 = MultiFileBatchDatasetERA5(input_paths, input_variable_name, input_batch_size, device=device,
                                       apply_mean=False, mean_dims=(1, 2),replace_nan_with_zero=False,
                                       apply_interpolation=True, target_size=(72, 144),qie=qie,
                                       resample_daily=False,var_name='q',normalize_skt = True,
                                       window_size=365,
                                       time_last= False,del_run=True,replace_nan_with_zero_0 = True,
                                       skt_std = False,file_idx = 0,max = 0,num = [],
                                       test = False,test_GLDAS20  = False,GLDAS=False,ERA5=True)
# directory_path = 'SHFLX'
#
# # 获取目录下所有符合条件的文件路径
# input_paths2 = [os.path.join(directory_path, filename)
#                for filename in os.listdir(directory_path)
#                if filename.endswith('.nc')]
# input_paths2.sort()
# input_paths2 = input_paths2[4:76]
# print(input_paths2)
# input_variable_name2 = 'SHFLX'  # 变量名
# input_batch_size2 = 64  # 批次大小
#
# # 检查是否有可用的 GPU
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# qie = False
# input_dataset4 = MultiFileBatchDataset(input_paths2, input_variable_name2, input_batch_size2, device=device,
#                                        replace_nan_with_zero = False,
#                                        apply_mean=False, mean_dims=(1, 2),apply_interpolation=True,
#                                        target_size=(72, 144),qie=qie,replace_nan_with_zero_0 = True,
#                                        resample_daily=False,var_name='SHFLX',
#                                        normalize_lai = True,slt_std = False,
#                                        time_last = True,file_idx = 0,max = 0,num = [])
directory_path = '1'

# 获取目录下所有符合条件的文件路径
input_paths2 = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('instant.nc')]
input_paths2.sort()
input_paths2 = input_paths2[0:]
print(input_paths2)
input_variable_name2 = 'u10'  # 变量名
input_batch_size2 = 64  # 批次大小

# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
input_dataset5 = MultiFileBatchDatasetERA5(input_paths, input_variable_name, input_batch_size, device=device,
                                       apply_mean=False, mean_dims=(1, 2),replace_nan_with_zero=False,
                                       apply_interpolation=True, target_size=(72, 144),qie=qie,
                                       resample_daily=False,var_name='u10',normalize_skt = True,
                                       window_size=365,
                                       time_last= False,del_run=True,replace_nan_with_zero_0 = True,
                                       skt_std = False,file_idx = 0,max = 0,num = [],
                                       test = False,test_GLDAS20  = False,GLDAS=False,ERA5=True)
directory_path = '1'

# 获取目录下所有符合条件的文件路径
input_paths2 = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('instant.nc')]
input_paths2.sort()
input_paths2 = input_paths2[0:]
print(input_paths2)
input_variable_name2 = 'v10'  # 变量名
input_batch_size2 = 64  # 批次大小

# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
input_dataset6 = MultiFileBatchDatasetERA5(input_paths, input_variable_name, input_batch_size, device=device,
                                       apply_mean=False, mean_dims=(1, 2),replace_nan_with_zero=False,
                                       apply_interpolation=True, target_size=(72, 144),qie=qie,
                                       resample_daily=False,var_name='v10',normalize_skt = True,
                                       window_size=365,
                                       time_last= False,del_run=True,replace_nan_with_zero_0 = True,
                                       skt_std = False,file_idx = 0,max = 0,num = [],
                                       test = False,test_GLDAS20  = False,GLDAS=False,ERA5=True)

directory_path = '1'

# 获取目录下所有符合条件的文件路径
output_paths = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('instant.nc')]
output_paths.sort()
output_paths = output_paths[0:]
print(output_paths)
output_variable_name = 'lai_hv'  # 变量名
output_batch_size = 64  # 批次大小

# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
input_dataset7 =MultiFileBatchDatasetERA5(input_paths, input_variable_name, input_batch_size, device=device,
                                       apply_mean=False, mean_dims=(1, 2),replace_nan_with_zero=False,
                                       apply_interpolation=True, target_size=(72, 144),qie=qie,
                                       resample_daily=False,var_name='lai_hv',normalize_skt = True,
                                       window_size=365,
                                       time_last= False,del_run=True,replace_nan_with_zero_0 = True,
                                       skt_std = False,file_idx = 0,max = 0,num = [],
                                       test = False,test_GLDAS20  = False,GLDAS=False,ERA5=True)

directory_path = '1'

# 获取目录下所有符合条件的文件路径
output_paths = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('instant.nc')]
output_paths.sort()
output_paths = output_paths[0:]
print(output_paths)
output_variable_name = 'lai_lv'  # 变量名
output_batch_size = 64  # 批次大小

# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
input_dataset8 =MultiFileBatchDatasetERA5(input_paths, input_variable_name, input_batch_size, device=device,
                                       apply_mean=False, mean_dims=(1, 2),replace_nan_with_zero=False,
                                       apply_interpolation=True, target_size=(72, 144),qie=qie,
                                       resample_daily=False,var_name='lai_lv',normalize_skt = True,
                                       window_size=365,
                                       time_last= False,del_run=True,replace_nan_with_zero_0 = True,
                                       skt_std = False,file_idx = 0,max = 0,num = [],
                                       test = False,test_GLDAS20  = False,GLDAS=False,ERA5=True)

train_combined_dataset = Combined_Dataset9_(out_dataset1,out_dataset2,input_dataset3,input_dataset5,input_dataset6
                                           ,input_dataset7,input_dataset8)

train_loader = DataLoader(train_combined_dataset, batch_size=1)

# import os
# import numpy as np
# import torch
# from netCDF4 import Dataset
# from datetime import datetime, timedelta
#
# # ----------------------
# # 1. 配置参数（含路径和批次范围）
# # ----------------------
# # 存储路径（确保存在）
# SAVE_DIR = "/mnt/hdb/LXH/ERA5/Wu/"
# os.makedirs(SAVE_DIR, exist_ok=True)
# # 批次范围（前五组数据的batch_idx，假设从0开始）
# BATCH_START = 30
# BATCH_END = 39  # 0-4共5组数据
# # 经纬度坐标
# lat = np.linspace(-90, 90, 72)
# lon = np.linspace(0, 360, 144)
# # 时间坐标（365天，起始日期）
# start_date = datetime(2020, 1, 1)
# time = np.arange(365)  # 天数（相对于start_date）
# # 变量单位（用于文件名和NC属性）
# var_units = {
#     'inputs3': 'q',  # 风速单位
#     'inputs5': 'u',  # 湿度单位
#     'inputs6': 'v',  # 气压单位
#     'inputs7': 'lai'  # 水汽含量单位
# }
# # ----------------------
# # 2. 读取指定批次范围数据并计算均值
# # ----------------------
# data_buffers = {k: [] for k in var_units.keys()}  # 存储五组原始数据
# collected_batches = 0
# for batch_idx, (inputs3, inputs5, inputs6, inputs7, targets1, targets2) in enumerate(train_loader):
#     # 仅处理批次范围内的数据（BATCH_START到BATCH_END，共5组）
#     if batch_idx < BATCH_START:
#         continue
#     if batch_idx > BATCH_END:
#         break
#
#     # 提取变量并转为numpy数组（[365,72,144]）
#     vars = [inputs3, inputs5, inputs6, inputs7]
#     var_names = var_units.keys()
#
#     for var, name in zip(vars, var_names):
#         # 转为numpy并处理批次维度
#         var_np = var.cpu().detach().numpy().squeeze()
#         # 强制形状为 (365,72,144)（根据实际数据调整）
#         if var_np.ndim == 4:  # 若有批次维度 (N,365,72,144)，取第一个样本
#             var_np = var_np[0]
#         assert var_np.shape == (365, 72, 144), f"{name}形状错误：{var_np.shape}"
#         data_buffers[name].append(var_np)
#
#     collected_batches += 1
#     print(f"已收集批次：{collected_batches}/5")
# # 计算五组数据的均值（合并后求平均）
# for var_name, buffers in data_buffers.items():
#     # 合并5组数据并求均值
#     combined = np.stack(buffers, axis=0)  # (5, 365, 72, 144)
#     mean_data = np.mean(combined, axis=0)  # (365, 72, 144)
#
#     # 生成文件名（批次0-4，单位替换特殊字符）
#     unit = var_units[var_name].replace('/', '-')
#     filename = f"{var_name}_batch30-39(2012-2022)_units-{unit}.nc"
#     nc_path = os.path.join(SAVE_DIR, filename)
#
#     # 保存NC文件
#     with Dataset(nc_path, 'w', format='NETCDF4') as nc:
#         nc.createDimension('time', 365)
#         nc.createDimension('lat', 72)
#         nc.createDimension('lon', 144)
#
#         nc.createVariable('time', 'i4', ('time',))[:] = time
#         nc.createVariable('lat', 'f4', ('lat',))[:] = lat
#         nc.createVariable('lon', 'f4', ('lon',))[:] = lon
#
#         data_var = nc.createVariable(var_name, 'f4', ('time', 'lat', 'lon'), zlib=True)
#         data_var[:] = mean_data
#         data_var.units = var_units[var_name]
#
#     print(f"保存成功：{nc_path} | 形状：{mean_data.shape}")

xdim, ydim, cdim = 72, 144, 4  # 输入维度
op_train = 'on'  # 模拟训练标志
if op_train == 'on':
    '''
    moxing 1
    '''
    # 初始化模型
    model = MyModel20(xdim, ydim, cdim)
    # model.half()
    model = model.to(device)
    # 初始化优化器
    initial_lr = 0.0001
    optimizer = optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
    '''
    moxing 2
    '''
    # # 初始化模型
    # model2 = MyModel20(xdim, ydim, cdim)
    # # model.half()
    # model2 = model2.to(device)
    # # 初始化优化器
    # initial_lr = 0.01
    # optimizer2 = optim.AdamW(model2.parameters(), lr=initial_lr, weight_decay=1e-4)
    # scheduler2 = optim.lr_scheduler.ReduceLROnPlateau(optimizer2, factor=0.5, patience=5)
    '''
    相同参数
    '''
    criterion = nn.MSELoss()

    # -------------------------------------------------------------------------------------
    # # #
    checkpoint_path = '/home/gis/lxh/Model/Adam27/Model_epoch_20.pth'

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    # model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    start_epoch = checkpoint['epoch']
    # 如果保存了学习率，将其恢复
    current_lr = 0.00005  # 从 checkpoint 中读取学习率
    for param_group in optimizer.param_groups:
        param_group['lr'] = current_lr
    # ------------------------------------------------------------------------------------------

    num_epochs = 200  # 减少训练轮数以加快示例速度
    history = {'loss': []}
    batch_interval = 30  # 每 5 个批次输出一次平均损失
    all_batch_losses = []  # 用于存储每个 batch_interval 后的损失

    csv_path = '/home/gis/lxh/Model/Adam27/ERA5_inputs7_batch30-39(2012-2022)_units-lai_1982_2024.csv'
    # csv_file_path_2 = '/home/gis/lxh/Model/Adam24/losses2.csv'
    ds = xr.open_dataset('/mnt/hdb/LXH/ERA5/Wu/inputs7_batch30-39(2012-2022)_units-lai.nc')
    inputs7_ = ds['inputs7'][:, :, :]

    model.eval()  # 设置为评估模式
    outputs = []
    inputs1_means = []
    inputs2_means = []

    for inputs3, inputs5, inputs6, inputs7, targets1, targets2 in train_loader:
        inputs7 =  torch.unsqueeze(torch.tensor(inputs7_.values), dim=0)
        # inputs5 = inputs5_
        # inputs6 = inputs6_
        # inputs7 = inputs7_
        # print('1')
        torch.autograd.set_detect_anomaly(True)
        inputs3, inputs5, inputs6, inputs7, targets1, targets2 = (
        inputs3.to(device), inputs5.to(device), inputs6.to(device), inputs7.to(device),
        targets1.to(device), targets2.to(device))
        print(inputs3.shape, inputs5.shape, inputs6.shape, inputs7.shape)
        print(targets1.shape, targets2.shape)

        '''
        inputs1, inputs2, inputs3, inputs4, inputs5, inputs6, inputs7
        LHFLX,   PRECC,   Q850,    SHFLX,   U850,    V850,    TAL
        '''
        inputs = torch.stack([inputs3, inputs5, inputs6, inputs7], dim=2)

        targets = torch.stack([targets1, targets2], dim=2)

        targets = targets.view(365, 2)
        inputs = inputs.view(-1, 4, 72, 144)  # 或使用 reshape
        # print(inputs.mean(dim=(2,3))[0:30])

        if torch.isnan(inputs).any() or torch.isinf(inputs).any():
            print("Warning: inputs contain NaN or Inf")

        inputs = inputs.float()  # 转成float32
        targets = targets.float()
        # print(targets[:,0], targets[:,1])

        optimizer.zero_grad()
        output_ = model(inputs)
        # output_ = model(inputs)
        print("原始输出形状:", output_.shape)  # 应为 [batch_size, 1]

        # 保持特征维度（关键修改点）
        # tensor_output = output_.mean(dim=0, keepdim=True).detach().cpu().numpy()  # 形状 [73, 1]
        # print(tensor_output)
        output_ = output_.squeeze(dim=1).detach().cpu().numpy()
        outputs.append(output_)
        # outputs.append(tensor_output)
        # print(outputs.shape)





        # print(outputs)
    # 合并结果（形状 [total_samples, 1]）

    outputs_array = np.concatenate(outputs, axis=0)
    print(outputs_array.shape)
    # 安全压缩单维度（现在可以执行）
    # outputs_array = outputs_array.squeeze(axis=-1)  # 形状变为 [total_samples]


    # 转换为DataFrame
    df = pd.DataFrame({
        # 'inputs1_mean': inputs1_means,
        'prediction1': outputs_array[:,0],
        'prediction2': outputs_array[:,1],
        'prediction': outputs_array[:,0]-outputs_array[:,1]
    })

    if os.path.exists(csv_path):
        # 读取已有数据
        existing_df = pd.read_csv(csv_path)
        # 将新数据作为新列追加，列名可以自定义，避免重复
        # 这里示例用后缀区分列名
        suffix = start_epoch
        while any(col.endswith(f"_{suffix}") for col in existing_df.columns):
            suffix += 1
        new_columns = {
            'prediction': f'prediction_{suffix}'
        }
        df.rename(columns=new_columns, inplace=True)
        # 合并数据，按行索引对齐
        combined_df = pd.concat([existing_df, df], axis=1)
    else:
        combined_df = df
    combined_df.to_csv(csv_path, index=False)






# def binning_perc(x, y, min, max, intv):
#     '''
#     Function for binning for percentile
#     x: 1d array
#     y: 1d array
#     min: minimum
#     max: maximum
#     intv: interval (percentile)
#
#     return: binned data [2,n_bin]
#     '''
#
#     # compute percentile of dat1
#     rank = np.argsort(x)  # 对x进行一个排序
#     tdim = len(x)  # 计算这个数组里面的长度 敏感区域里面有多少的栅格点
#
#     # make bin list
#     n_bin = int((max - min) / intv) + 1  # 边界 最小边界为2.5 最大为97.5 每次增加5 需要增加20次 计算20次
#     bin_list = []
#     for i in range(n_bin):
#         loc = rank[int((min + (i * intv)) / 100 * tdim) - 1]
#         bin_list = np.append(bin_list, x[loc])
#
#     n_bin += 1
#
#     # binning
#     dat_bin = np.zeros((2, n_bin))
#     for i in range(n_bin):
#
#         if i == 0:
#             bin = bin_list[i]
#             loc = np.argwhere(x >= bin).reshape(-1)
#
#         elif i < (n_bin - 1):
#             bin1 = bin_list[i - 1]
#             bin2 = bin_list[i]
#             loc1 = np.argwhere(x < bin1).reshape(-1)
#             loc2 = np.argwhere(x >= bin2).reshape(-1)
#             loc = np.append(loc1, loc2)
#
#         elif i == (n_bin - 1):
#             bin = bin_list[i - 1]
#             loc = np.argwhere(x <= bin).reshape(-1)
#
#         tmp1 = np.delete(x, loc)
#         tmp2 = np.delete(y, loc)
#
#         if len(tmp1) == 0:
#             dat_bin[0, i] = 0
#             dat_bin[1, i] = 0
#         else:
#             dat_bin[0, i] = np.mean(tmp1)
#             dat_bin[1, i] = np.mean(tmp2)
#
#         dat_bin[0, i] = np.mean(tmp1)
#         dat_bin[1, i] = np.mean(tmp2)
#
#     return dat_bin
# def lon_to_xdim(lon_st, lon_nd, lon_int=2.5, lon_init=0.0):
#
#   x_st = int( ( ( lon_st - lon_init ) / lon_int ) )
#   x_nd = int( ( ( lon_nd - lon_init ) / lon_int ) + 1 )
#
#   return x_st, x_nd
#
# #===========================================================================
# # Function for converting latitude to Y-dimension
# #===========================================================================
# def lat_to_ydim(lat_st, lat_nd, lat_int=2.5, lat_init=-90.0):
#
#   y_st = int( ( lat_st - lat_init ) / lat_int )
#   y_nd = int( ( ( lat_nd - lat_init ) / lat_int ) + 1 )
#
#   return y_st, y_nd
#
# def crop_area(dat, lon1, lon2, lat1, lat2):
#
#     # crop [14965,55,160] -> [14965,ydim,xdim]
#     x1, x2 = lon_to_xdim(lon1, lon2, 2.5, 0)
#     y1, y2 = lat_to_ydim(lat1, lat2, 2.5, -60)
#     dat_crop = dat[:,y1:y2,x1:x2]
#
#     # flatten [14965,ydim,xdim] -> [14965*ydim*xdim]
#     dat_crop = dat_crop.reshape(-1)
#
#     return dat_crop
#
#
# area = dict()
# area[0,0] = [200, 210, 0, 10]




# def validate_model():
#     # 1. 初始化配置
#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     print(f"Using device: {device}")
#     radius = 2  # 5x5区域半径
#     output_list = []  # 用于存储每个样本的二维输出矩阵
#     # 3. 初始化模型
#     xdim, ydim, cdim = 72, 144, 2  # 替换为你的实际输入维度
#     model = MyModel14(xdim, ydim, cdim).to(device)
#     # 4. 加载最佳模型权重
#     checkpoint_path = '/home/gis/lxh/Model/Adam21/Model_epoch_35.pth'  # 替换为你要验证的模型路  径
#
#     if not os.path.exists(checkpoint_path):
#         raise FileNotFoundError(f"Checkpoint file {checkpoint_path} not found!")
#
#     checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
#     start_epoch = checkpoint['epoch']
#
#     # 处理可能的键名不匹配
#     if 'model_state_dict' in checkpoint:
#         model.load_state_dict(checkpoint['model_state_dict'])
#     else:  # 直接加载如果文件只有模型参数
#         model.load_state_dict(checkpoint)
#     # print("Model loaded!")
#
#     csv_path5 = '/home/gis/lxh/Model/Adam21/TAI_ERA5_365_1y.csv'
#
#     model.eval()  # 设置为评估模式
#     all_inputs1 = []
#     all_inputs2 = []
#     for inputs1, inputs2 in train_loader:
#         print(inputs1.mean())
#         print(inputs2.mean())
#         all_inputs1.append(inputs1)
#         all_inputs2.append(inputs2)
#
#
#     ds = xr.open_dataset('/home/gis/lxh/Model/Adam21/Occlusion_ERA5_77.nc')
#     # 把 list 中的 Tensor 沿 batch 维度拼接
#     all_inputs1 = torch.cat(all_inputs1, dim=0).float()  # 形状 (N, C1, H, W)
#     all_inputs2 = torch.cat(all_inputs2, dim=0) .float() # 形状 (N, C2, H, W)
#     # 再沿通道维度拼接
#     # inputs = torch.cat([all_inputs1, all_inputs2], dim=1).float()  # 形状 (N, C1+C2, H, W)
#     batch_size, time_steps, h, w = all_inputs1.shape
#     inputs1_reshaped = all_inputs1.reshape(batch_size * time_steps, h, w)  # (730, 72, 144)
#     inputs2_reshaped = all_inputs2.reshape(batch_size * time_steps, h, w)  # (730, 72, 144)
#     # 查看数据集的基本信息
#     occ_dd = ds['output'][365:365*4,:,:]
#     prcp1 = inputs1_reshaped
#     prcp2 = inputs2_reshaped
#
#     occ_dd = occ_dd.values  # xarray.DataArray 转 numpy
#     prcp1 = prcp1.cpu().numpy()  # GPU Tensor 转 CPU numpy
#     prcp2 = prcp2.cpu().numpy()  # GPU Tensor 转 CPU numpy
#
#
#     print(occ_dd.shape)
#     print(prcp1.shape)
#     print(prcp2.shape)
#
#
#     bins_dd1, bins_dd2 = [], []
#     for i in range(1):
#         n_area = 1
#         occ_dd_crop, prcp1_crop, prcp2_crop = [], [], []
#         for j in range(n_area):
#             lon1, lon2, lat1, lat2 = area[i, j]
#             tmp1 = crop_area(occ_dd, lon1, lon2, lat1, lat2)
#             tmp2 = crop_area(prcp1, lon1, lon2, lat1, lat2)
#             tmp3 = crop_area(prcp2, lon1, lon2, lat1, lat2)
#
#             occ_dd_crop = np.append(occ_dd_crop, tmp1)
#             prcp1_crop = np.append(prcp1_crop, tmp2)
#             prcp2_crop = np.append(prcp2_crop, tmp3)
#
#         tmp1 = binning_perc(prcp1_crop, occ_dd_crop, 5, 95, 5)
#         tmp2 = binning_perc(prcp2_crop, occ_dd_crop, 5, 95, 5)
#         bins_dd1 = np.append(bins_dd1, tmp1)
#         bins_dd2 = np.append(bins_dd2, tmp2)
#     print(bins_dd1.shape)
#     print(bins_dd2.shape)
#
#     bins_dd1 = bins_dd1.reshape(1, 2, -1)
#     bins_dd2 = bins_dd2.reshape(1, 2, -1)
#     n1_bin = bins_dd2.shape[2]
#     n2_bin = bins_dd2.shape[2]
#
#     for i in range(1):
#         loc = np.argsort(np.abs(bins_dd1[i, 0, :]))[0]
#
#
#         refer_cnn1 = bins_dd1[i, 1, loc]
#         refer_cnn2 = bins_dd2[i, 1, loc]
#
#         bins_dd1[i, 1, :] = bins_dd1[i, 1, :] - refer_cnn1
#         bins_dd2[i, 1, :] = bins_dd2[i, 1, :] - refer_cnn2
#
#
#
#     print(bins_dd1)
#
#     print(bins_dd2)
#
#
#
#
#
#
#
#     # all_inputs1 = torch.cat(all_inputs1, dim=0)
#     # all_inputs2 = torch.cat(all_inputs2, dim=0)
#     # all_inputs_1 = all_inputs1.reshape(-1, 72, 144).cpu().numpy()  # 3*365=1095
#     # all_inputs_2 = all_inputs2.reshape(-1, 72, 144).cpu().numpy()  # 3*365=1095
#     #
#     # for i in range(5):
#     #     if i == 4:
#     #         fs = 1.0  # 采样频率，1次/天
#     #         cutoff = 1 / 365  # 截止频率，约0.00274 次/天
#     #         b, a = butter_lowpass(cutoff, fs, order=4)
#     #         all_inputs1 = filtfilt(b, a, all_inputs_1, axis=0)
#     #         all_inputs2 = filtfilt(b, a, all_inputs_2, axis=0)
#     #
#     #         all_inputs1 = torch.from_numpy(all_inputs1.copy()).to(device)
#     #         all_inputs2 = torch.from_numpy(all_inputs2.copy()).to(device)
#     #
#     #         all_inputs1 = all_inputs1.unsqueeze(1)
#     #         all_inputs2 = all_inputs2.unsqueeze(1)
#     #         print(all_inputs1.mean())
#     #         print(all_inputs2.mean())
#     #         inputs = torch.cat([all_inputs1, all_inputs2], dim=1).float()
#     #         batch_size = 365
#     #         outputs5 = []
#     #         model.eval()
#     #         with torch.no_grad():
#     #             for j in range(0, inputs.shape[0], batch_size):
#     #                 batch = inputs[j:j + batch_size]
#     #                 output_ = model(batch)
#     #                 output_ = output_.squeeze(dim=1).detach().cpu().numpy()
#     #                 if output_.ndim == 0:
#     #                     output_ = output_[np.newaxis]
#     #                 outputs5.append(output_)
#     #
#     #
#     #
#     # outputs_array5 = np.concatenate(outputs5, axis=0)
#     #
#     # # 转换为DataFrame
#     #
#     # df5 = pd.DataFrame({
#     #     'prediction': outputs_array5
#     # })
#     #
#     #
#     # if os.path.exists(csv_path5):
#     #     # 读取已有数据
#     #     existing_df = pd.read_csv(csv_path5)
#     #
#     #     suffix = start_epoch
#     #     while any(col.endswith(f"_{suffix}") for col in existing_df.columns):
#     #         suffix += 1
#     #     new_columns = {
#     #         'inputs1mean': f'inputs1mean_{suffix}',
#     #         'inputs2mean': f'inputs2mean_{suffix}',
#     #         'prediction': f'prediction_{suffix}'
#     #     }
#     #     df5.rename(columns=new_columns, inplace=True)
#     #     # 合并数据，按行索引对齐
#     #     combined_df5 = pd.concat([existing_df, df5], axis=1)
#     # else:
#     #     combined_df5 = df5
#     #
#     #
#     #
#     # combined_df5.to_csv(csv_path5, index=False)
#
#
# # 运行验证
# if __name__ == "__main__":
#     validate_model()



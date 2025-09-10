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
from Combined import Combined_Dataset3,zero_4d_based_on_a2,custom_collate_fn,Combined_Dataset2,Combined_Dataset1
from Net import MyModel11,MyModel9,MyModel13,MyModel14,MyModel20_1
from scipy.signal import butter, filtfilt
import os
import xarray as xr
import torch
import pandas as pd
from lanczos import lanczos,butter_lowpass,butter_bandpass,butter_highpass

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.chdir('/mnt/hdb/LXH/data/Era5/')

directory_path = '1985_1994_t2m'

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
                                       test = False,test_GLDAS20  = True,GLDAS=False,ERA5=True)
# # ——————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————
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
                                       test_GLDAS20  = True,GLDAS = False,ERA5=True)

# ——————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————
# directory_path = 'GLDAS'
#
# # 获取目录下所有符合条件的文件路径
# output_paths = [os.path.join(directory_path, filename)
#                for filename in os.listdir(directory_path)
#                if filename.endswith('.nc.nc')]
# output_paths.sort()
# output_paths = output_paths[29:30]
# print(output_paths)
# output_variable_name = 'TLAI'  # 变量名
# output_batch_size = 64  # 批次大小
#
# # 检查是否有可用的 GPU
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# qie = False
# output_dataset = MultiFileBatchDataset(output_paths, output_variable_name, output_batch_size, device=device,
#                                        apply_mean=True, mean_dims=(1, 2),replace_nan_with_zero=True,normalize_lai=False,
#                                        lai_std=True,time_last= True,replace_nan_with_zero_0 = True,window_size = 73,
#                                        qie=qie,file_idx = 0,max = 0,num = [],del_run = True,resample_daily=True)

#------------------------



test_combined_dataset = Combined_Dataset2(input_dataset1,input_dataset2)

train_loader = DataLoader(test_combined_dataset, batch_size=1)

# for i, j in test_combined_dataset:
#     print(i.shape)
#     print(j.shape)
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

def validate_model():
    # 1. 初始化配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    radius = 3   # 5x5区域半径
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
    # print("Model loaded!")
    csv_path1 = '/home/gis/lxh/Model/Adam26/TAI_MERRA2_365_10d.csv'
    csv_path2 = '/home/gis/lxh/Model/Adam26/TAI_MERRA2_365_10d_30d.csv'
    csv_path3 = '/home/gis/lxh/Model/Adam26/TAI_MERRA2_365_30d_90d.csv'
    csv_path4 = '/home/gis/lxh/Model/Adam26/TAI_MERRA2_365_90d_1y.csv'
    csv_path5 = '/home/gis/lxh/Model/Adam26/TAI_MERRA2_365_1y.csv'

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



    all_inputs1 = []
    all_inputs2 = []

    # for inputs1, inputs2 in train_loader:
    #     all_inputs1.append(inputs1)
    #     all_inputs2.append(inputs2)
    # all_inputs1 = torch.cat(all_inputs1, dim=0)
    # all_inputs2 = torch.cat(all_inputs2, dim=0)
    # Era5_inputs1 = all_inputs1.reshape(-1, 72, 144).cpu().numpy()  # 3*365=1095
    # all_inputs_2 = all_inputs2.reshape(-1, 72, 144).cpu().numpy()  # 3*365=1095

    # fs = 1.0  # 采样频率，1次/天
    # cutoff = 1 / 365  # 截止频率，约0.00274 次/天
    # b, a = butter_lowpass(cutoff, fs, order=4)
    # all_inputs1 = filtfilt(b, a, Era5_inputs1, axis=0)
    # all_inputs2 = filtfilt(b, a, Era5_inputs2, axis=0)
    #
    # all_inputs1 = torch.from_numpy(all_inputs1.copy()).to(device)
    # all_inputs2 = torch.from_numpy(all_inputs2.copy()).to(device)
    #
    # all_inputs1 = all_inputs1.unsqueeze(1)
    # all_inputs2 = all_inputs2.unsqueeze(1)
    # print(all_inputs1.mean())
    # print(all_inputs2.mean())
    # inputs = torch.cat([all_inputs1, all_inputs2], dim=1).float()
    batch_size = 365
    outputs3 = []
    model.eval()

    for i in range(5):
        if i == 0:
            # all_inputs1 = lanczos(all_inputs1, typ='band', dt=1, cut1=365)
            # all_inputs2 = lanczos(all_inputs2, typ='band', dt=1, cut1=365)
            fs = 1.0  # 采样频率：1次/天
            cutoff = 0.1  # 截止频率：0.1次/天，对应10天周期
            b, a = butter_highpass(cutoff, fs, order=4)
            all_inputs1 = filtfilt(b, a, Merra2_inputs1, axis=0)
            all_inputs2 = filtfilt(b, a, Merra2_inputs2, axis=0)

            all_inputs1 = torch.from_numpy(all_inputs1.copy()).to(device)
            all_inputs2 = torch.from_numpy(all_inputs2.copy()).to(device)

            all_inputs1 = all_inputs1.unsqueeze(1)
            all_inputs2 = all_inputs2.unsqueeze(1)
            print(all_inputs1.mean())
            print(all_inputs2.mean())
            inputs = torch.cat([all_inputs1, all_inputs2], dim=1).float()
            batch_size = 365
            outputs1 = []
            model.eval()
            with torch.no_grad():
                for j in range(0, inputs.shape[0], batch_size):
                    batch = inputs[j:j + batch_size]
                    output_ = model(batch)
                    output_ = output_.squeeze(dim=1).detach().cpu().numpy()
                    if output_.ndim == 0:
                        output_ = output_[np.newaxis]
                    outputs1.append(output_)
            # outputs_array = np.concatenate(outputs1, axis=0)

        elif i == 1:
            fs = 1.0  # 采样频率，1次/天
            lowcut = 1 / 30  # 低截止频率，约0.0333 次/天
            highcut = 1 / 10  # 高截止频率，0.1 次/天
            b, a = butter_bandpass(lowcut, highcut, fs, order=4)
            all_inputs1 = filtfilt(b, a, Merra2_inputs1, axis=0)
            all_inputs2 = filtfilt(b, a, Merra2_inputs2, axis=0)

            all_inputs1 = torch.from_numpy(all_inputs1.copy()).to(device)
            all_inputs2 = torch.from_numpy(all_inputs2.copy()).to(device)

            all_inputs1 = all_inputs1.unsqueeze(1)
            all_inputs2 = all_inputs2.unsqueeze(1)
            print(all_inputs1.mean())
            print(all_inputs2.mean())
            inputs = torch.cat([all_inputs1, all_inputs2], dim=1).float()
            batch_size = 365
            outputs2 = []
            model.eval()
            with torch.no_grad():
                for j in range(0, inputs.shape[0], batch_size):
                    batch = inputs[j:j + batch_size]
                    output_ = model(batch)
                    output_ = output_.squeeze(dim=1).detach().cpu().numpy()
                    if output_.ndim == 0:
                        output_ = output_[np.newaxis]
                    outputs2.append(output_)
            # outputs_array = np.concatenate(outputs2, axis=0)
        elif i == 2:
            fs = 1.0  # 采样频率，1次/天
            lowcut = 1 / 90  # 低截止频率，约0.0111 次/天
            highcut = 1 / 30  # 高截止频率，约0.0333 次/天
            b, a = butter_bandpass(lowcut, highcut, fs, order=4)
            all_inputs1 = filtfilt(b, a, Merra2_inputs1, axis=0)
            all_inputs2 = filtfilt(b, a, Merra2_inputs2, axis=0)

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
                    batch = inputs[j:j + batch_size]
                    output_ = model(batch)
                    output_ = output_.squeeze(dim=1).detach().cpu().numpy()
                    if output_.ndim == 0:
                        output_ = output_[np.newaxis]
                    outputs3.append(output_)
        elif i == 3:
            fs = 1.0  # 采样频率，1次/天
            lowcut = 1 / 365  # 低截止频率，约0.00274 次/天
            highcut = 1 / 90  # 高截止频率，约0.0111 次/天
            b, a = butter_bandpass(lowcut, highcut, fs, order=4)
            all_inputs1 = filtfilt(b, a, Merra2_inputs1, axis=0)
            all_inputs2 = filtfilt(b, a, Merra2_inputs2, axis=0)

            all_inputs1 = torch.from_numpy(all_inputs1.copy()).to(device)
            all_inputs2 = torch.from_numpy(all_inputs2.copy()).to(device)

            all_inputs1 = all_inputs1.unsqueeze(1)
            all_inputs2 = all_inputs2.unsqueeze(1)
            print(all_inputs1.mean())
            print(all_inputs2.mean())
            inputs = torch.cat([all_inputs1, all_inputs2], dim=1).float()
            batch_size = 365
            outputs4 = []
            model.eval()
            with torch.no_grad():
                for j in range(0, inputs.shape[0], batch_size):
                    batch = inputs[j:j + batch_size]
                    output_ = model(batch)
                    output_ = output_.squeeze(dim=1).detach().cpu().numpy()
                    if output_.ndim == 0:
                        output_ = output_[np.newaxis]
                    outputs4.append(output_)
        elif i == 4:
            fs = 1.0  # 采样频率，1次/天
            cutoff = 1 / 365  # 截止频率，约0.00274 次/天
            b, a = butter_lowpass(cutoff, fs, order=4)
            all_inputs1 = filtfilt(b, a, Merra2_inputs1, axis=0)
            all_inputs2 = filtfilt(b, a, Merra2_inputs2, axis=0)

            all_inputs1 = torch.from_numpy(all_inputs1.copy()).to(device)
            all_inputs2 = torch.from_numpy(all_inputs2.copy()).to(device)

            all_inputs1 = all_inputs1.unsqueeze(1)
            all_inputs2 = all_inputs2.unsqueeze(1)
            print(all_inputs1.mean())
            print(all_inputs2.mean())
            inputs = torch.cat([all_inputs1, all_inputs2], dim=1).float()
            batch_size = 365
            outputs5 = []
            model.eval()
            with torch.no_grad():
                for j in range(0, inputs.shape[0], batch_size):
                    batch = inputs[j:j + batch_size]
                    output_ = model(batch)
                    output_ = output_.squeeze(dim=1).detach().cpu().numpy()
                    if output_.ndim == 0:
                        output_ = output_[np.newaxis]
                    outputs5.append(output_)


    outputs_array1 = np.concatenate(outputs1, axis=0)
    outputs_array2 = np.concatenate(outputs2, axis=0)
    outputs_array3 = np.concatenate(outputs3, axis=0)
    outputs_array4 = np.concatenate(outputs4, axis=0)
    outputs_array5 = np.concatenate(outputs5, axis=0)

    # 转换为DataFrame
    df1 = pd.DataFrame({
        'prediction': outputs_array1
    })
    df2 = pd.DataFrame({
        'prediction': outputs_array2
    })
    df3 = pd.DataFrame({
        'prediction': outputs_array3
    })
    df4 = pd.DataFrame({
        'prediction': outputs_array4
    })
    df5 = pd.DataFrame({
        'prediction': outputs_array5
    })

    if os.path.exists(csv_path1):
        # 读取已有数据
        existing_df = pd.read_csv(csv_path1)

        suffix = start_epoch
        while any(col.endswith(f"_{suffix}") for col in existing_df.columns):
            suffix += 1
        new_columns = {
            'inputs1mean': f'inputs1mean_{suffix}',
            'inputs2mean': f'inputs2mean_{suffix}',
            'prediction': f'prediction_{suffix}'
        }
        df1.rename(columns=new_columns, inplace=True)
        # 合并数据，按行索引对齐
        combined_df1 = pd.concat([existing_df, df1], axis=1)
    else:
        combined_df1 = df1

    if os.path.exists(csv_path2):
        # 读取已有数据
        existing_df = pd.read_csv(csv_path2)

        suffix = start_epoch
        while any(col.endswith(f"_{suffix}") for col in existing_df.columns):
            suffix += 1
        new_columns = {
            'inputs1mean': f'inputs1mean_{suffix}',
            'inputs2mean': f'inputs2mean_{suffix}',
            'prediction': f'prediction_{suffix}'
        }
        df2.rename(columns=new_columns, inplace=True)
        # 合并数据，按行索引对齐
        combined_df2 = pd.concat([existing_df, df2], axis=1)
    else:
        combined_df2 = df2

    if os.path.exists(csv_path3):
        # 读取已有数据
        existing_df = pd.read_csv(csv_path3)

        suffix = start_epoch
        while any(col.endswith(f"_{suffix}") for col in existing_df.columns):
            suffix += 1
        new_columns = {
            'inputs1mean': f'inputs1mean_{suffix}',
            'inputs2mean': f'inputs2mean_{suffix}',
            'prediction': f'prediction_{suffix}'
        }
        df3.rename(columns=new_columns, inplace=True)
        # 合并数据，按行索引对齐
        combined_df3 = pd.concat([existing_df, df3], axis=1)
    else:
        combined_df3= df3

    if os.path.exists(csv_path4):
        # 读取已有数据
        existing_df = pd.read_csv(csv_path4)

        suffix = start_epoch
        while any(col.endswith(f"_{suffix}") for col in existing_df.columns):
            suffix += 1
        new_columns = {
            'inputs1mean': f'inputs1mean_{suffix}',
            'inputs2mean': f'inputs2mean_{suffix}',
            'prediction': f'prediction_{suffix}'
        }
        df4.rename(columns=new_columns, inplace=True)
        # 合并数据，按行索引对齐
        combined_df4 = pd.concat([existing_df, df4], axis=1)
    else:
        combined_df4 = df4

    if os.path.exists(csv_path5):
        # 读取已有数据
        existing_df = pd.read_csv(csv_path5)

        suffix = start_epoch
        while any(col.endswith(f"_{suffix}") for col in existing_df.columns):
            suffix += 1
        new_columns = {
            'inputs1mean': f'inputs1mean_{suffix}',
            'inputs2mean': f'inputs2mean_{suffix}',
            'prediction': f'prediction_{suffix}'
        }
        df5.rename(columns=new_columns, inplace=True)
        # 合并数据，按行索引对齐
        combined_df5 = pd.concat([existing_df, df5], axis=1)
    else:
        combined_df5 = df5


    combined_df1.to_csv(csv_path1, index=False)
    combined_df2.to_csv(csv_path2, index=False)
    combined_df3.to_csv(csv_path3, index=False)
    combined_df4.to_csv(csv_path4, index=False)
    combined_df5.to_csv(csv_path5, index=False)


# 运行验证
if __name__ == "__main__":
    validate_model()



import os

import pandas as pd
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
np.set_printoptions(threshold=np.inf)  # 设置numpy打印阈值为无限大
from Dataset1 import MultiFileBatchDataset
from Combined import Combined_Dataset3,zero_4d_based_on_a2,custom_collate_fn,Combined_Dataset2,Combined_Dataset9
from Net import MyModel11,MyModel9,MyModel13,MyModel14,MyModel18,MyModel20

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.chdir('/mnt/usb/data/')


directory_path = 'T850'
# 获取目录下所有符合条件的文件路径
input_paths = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('.nc')]
input_paths.sort()
input_paths = input_paths[76:78]
print(input_paths)
input_variable_name = 'T850'  # 变量名
input_batch_size = 64  # 批次大小
# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
out_dataset1 = MultiFileBatchDataset(input_paths, input_variable_name, input_batch_size, device=device,
                                       apply_mean=True, mean_dims=(1, 2),replace_nan_with_zero=True,
                                       apply_interpolation=True, target_size=(72, 144),qie=qie,
                                       resample_daily=False,var_name='T850',normalize_skt = True,
                                       time_last= True,skt_std = False,
                                       file_idx = 0,max = 0,num = [])
# 创建自定义 Dataset
#dataset1 = MultiFileBatchDataset(file_paths, variable_name, batch_size, device=device)

directory_path = 'TSLO'

# 获取目录下所有符合条件的文件路径
input_paths2 = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('.nc.nc')]
input_paths2.sort()
input_paths2 = input_paths2[76:78]
print(input_paths2)
input_variable_name2 = 'TSOI_10CM'  # 变量名
input_batch_size2 = 64  # 批次大小

# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
out_dataset2 = MultiFileBatchDataset(input_paths2, input_variable_name2, input_batch_size2, device=device,
                                       replace_nan_with_zero = False,
                                       apply_mean=True, mean_dims=(1, 2),apply_interpolation=True,
                                       target_size=(72, 144),qie=qie,replace_nan_with_zero_0 = True,
                                       resample_daily=False,var_name='TSOI_10CM',
                                       normalize_slt = True,slt_std = False,
                                       time_last = True,file_idx = 0,max = 0,num = [])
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
#                                        time_last = True,file_idx = 0,max = 0,num = [])
#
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
directory_path = 'Q850'

# 获取目录下所有符合条件的文件路径
input_paths2 = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('.nc')]
input_paths2.sort()
input_paths2 = input_paths2[76:78]
print(input_paths2)
input_variable_name2 = 'Q850'  # 变量名
input_batch_size2 = 64  # 批次大小

# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
input_dataset3 = MultiFileBatchDataset(input_paths2, input_variable_name2, input_batch_size2, device=device,
                                       replace_nan_with_zero = False,
                                       apply_mean=False, mean_dims=(1, 2),apply_interpolation=True,
                                       target_size=(72, 144),qie=qie,replace_nan_with_zero_0 = True,
                                       resample_daily=False,var_name='Q850',
                                       normalize_lai = True,slt_std = False,
                                       time_last = True,file_idx = 0,max = 0,num = [])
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
directory_path = 'U850'

# 获取目录下所有符合条件的文件路径
input_paths2 = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('.nc')]
input_paths2.sort()
input_paths2 = input_paths2[76:78]
print(input_paths2)
input_variable_name2 = 'U850'  # 变量名
input_batch_size2 = 64  # 批次大小

# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
input_dataset5 = MultiFileBatchDataset(input_paths2, input_variable_name2, input_batch_size2, device=device,
                                       replace_nan_with_zero = False,
                                       apply_mean=False, mean_dims=(1, 2),apply_interpolation=True,
                                       target_size=(72, 144),qie=qie,replace_nan_with_zero_0 = True,
                                       resample_daily=False,var_name='U850',
                                       normalize_lai = True,slt_std = False,
                                       time_last = True,file_idx = 0,max = 0,num = [])
directory_path = 'V850'

# 获取目录下所有符合条件的文件路径
input_paths2 = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('.nc')]
input_paths2.sort()
input_paths2 = input_paths2[76:78]
print(input_paths2)
input_variable_name2 = 'V850'  # 变量名
input_batch_size2 = 64  # 批次大小

# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
input_dataset6 = MultiFileBatchDataset(input_paths2, input_variable_name2, input_batch_size2, device=device,
                                       replace_nan_with_zero = False,
                                       apply_mean=False, mean_dims=(1, 2),apply_interpolation=True,
                                       target_size=(72, 144),qie=qie,replace_nan_with_zero_0 = True,
                                       resample_daily=False,var_name='V850',
                                       normalize_lai = True,slt_std = False,
                                       time_last = True,file_idx = 0,max = 0,num = [])

directory_path = 'TAL'

# 获取目录下所有符合条件的文件路径
output_paths = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('.nc.nc')]
output_paths.sort()
output_paths = output_paths[76:78]
print(output_paths)
output_variable_name = 'TLAI'  # 变量名
output_batch_size = 64  # 批次大小

# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
input_dataset7 = MultiFileBatchDataset(output_paths, output_variable_name, output_batch_size, device=device,
                                       apply_mean=False, mean_dims=(1, 2),replace_nan_with_zero=True,
                                       normalize_lai=True,
                                       lai_std=True,time_last= True,replace_nan_with_zero_0 = True,
                                       qie=qie,file_idx = 0,max = 0,num = [])

train_combined_dataset = Combined_Dataset9(out_dataset1,out_dataset2,input_dataset3,input_dataset5,input_dataset6
                                           ,input_dataset7)

train_loader = DataLoader(train_combined_dataset, batch_size=1)

# for inputs1,inputs2,inputs3,inputs4,inputs5,inputs6,inputs7,targets1,targets2 in train_loader:
#     print(inputs1.shape)
#     print(targets1.shape)

xdim, ydim, cdim = 72, 144, 4  # 输入维度
max_batches_per_epoch = 9030  # 每个 epoch 中的最大训练批次数

import csv
import multiprocessing
# torch.set_printoptions(threshold=float('inf'))

def validate_model():
    # 1. 初始化配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 2. 加载测试数据集（需要你提供或修改数据路径）
    # 假设你已经有测试集的 DataLoader
    test_loader = DataLoader(train_combined_dataset, batch_size=1)  # 替换为你的测试数据加载器

    # 3. 初始化模型
    xdim, ydim, cdim = 72, 144, 4  # 替换为你的实际输入维度
    model = MyModel20(xdim, ydim, cdim).to(device)

    # 4. 加载最佳模型权重
    checkpoint_path = '/home/gis/lxh/Model/Adam25/Model_epoch_1.pth'  # 替换为你要验证的模型路  径
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file {checkpoint_path} not found!")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    # 处理可能的键名不匹配
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:  # 直接加载如果文件只有模型参数
        model.load_state_dict(checkpoint)

    model.eval()  # 设置为评估模式

    # 5. 初始化评估指标
    criterion_mse = nn.MSELoss()
    criterion_mae = nn.L1Loss()
    total_mse = 0.0
    total_mae = 0.0
    all_targets = []
    all_predictions = []
    predictions = []
    targets_list = []
    filename = "predictions13.csv"


    # 6. 运行验证
    with torch.no_grad():
        for inputs3, inputs5, inputs6, inputs7, targets1, targets2 in train_loader:
            # print('1')
            # print(targets.shape)
            # print(inputs1.shape)
            torch.autograd.set_detect_anomaly(True)
            inputs3, inputs5, inputs6, inputs7, targets1, targets2 = (
            inputs3.to(device), inputs5.to(device), inputs6.to(device), inputs7.to(device),
            targets1.to(device), targets2.to(device))

            inputs = torch.stack([inputs3, inputs5, inputs6, inputs7], dim=2)
            targets = torch.stack([targets1, targets2], dim=2)

            targets = targets.view(365, 2)
            inputs = inputs.view(-1, 4, 72, 144)  # 或使用 reshape

            # optimizer.zero_grad()
            inputs = inputs.float()  # 转成float32
            targets = targets.float()

            # print(inputs[200, 0, 40:50, :])
            # print(inputs[200, 1, 40:50, :])
            # print(inputs[:, 0, :, :].mean())
            # print(inputs[:, 1, :, :].mean())

            outputs = model(inputs)
            # print(inputs1*100000 == inputs2*100000)
            # print(outputs)
            # print(targets)

            # 转换为CPU numpy数组
            preds_np = outputs.detach().cpu().numpy()
            targets_np = targets.detach().cpu().numpy()
            # print(preds_np[:20])

            predictions.extend(preds_np)
            targets_list.extend(targets_np)
            # 计算指标
            total_mse += criterion_mse(outputs, targets).item()
            total_mae += criterion_mae(outputs, targets).item()
            # 收集数据用于R²计算
            all_targets.append(targets.cpu().numpy())
            print(len(all_targets))
            all_predictions.append(outputs.cpu().numpy())





        # 写入CSV文件
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Prediction', 'Target'])  # 写入列头
        for pred, target in zip(predictions, targets_list):
            writer.writerow([pred, target])
    # 7. 计算最终指标
    num_samples = len(test_loader.dataset)
    mse = total_mse / len(test_loader)
    mae = total_mae / len(test_loader)
    # 计算R²
    targets_np = np.concatenate(all_targets)
    preds_np = np.concatenate(all_predictions)
    # print('2312312312312312')
    print(targets_np.shape)
    print(preds_np.shape)
    # targets_np = targets_np.reshape(251*365,2)

    # 合并两个数组，列拼接
    # data = np.hstack((targets_np, preds_np))
    # 转成 DataFrame，方便保存
    # df = pd.DataFrame(data, columns=['target', 'prediction'])
    # 保存为 CSV 文件
    # df.to_csv('/home/gis/lxh/Model/Adam23/results13.csv', index=False)


    ss_res = np.sum((targets_np - preds_np) ** 2)
    ss_tot = np.sum((targets_np - np.mean(targets_np)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    # 8. 保存结果
    result = {
        'model_path': checkpoint_path,
        'mse': mse,
        'mae': mae,
        'r2_score': r2,
        'num_samples': num_samples,
        'validation_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    # 保存到CSV
    result_csv = '/home/gis/lxh/Model/Adam25/validation_results.csv'
    file_exists = os.path.exists(result_csv)

    with open(result_csv, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=result.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(result)
    # 9. 打印结果
    print("\nValidation Results:")
    print(f"Model: {checkpoint_path}")
    print(f"MSE: {mse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"R² Score: {r2:.4f}")
    print(f"Tested on {num_samples} samples")
    print(f"Results saved to {result_csv}")
    # 可选：可视化示例结果
    plot_samples(targets_np[:500], preds_np[:500])
def plot_samples(true, pred):
    """可视化前10个样本的预测结果"""
    plt.figure(figsize=(500, 6))
    plt.plot(true, 'b-', label='True Values')
    plt.plot(pred, 'r--', label='Predictions')
    plt.xlabel('Sample Index')
    plt.ylabel('Value')
    plt.title('True vs Predicted Values (First 10 Samples)')
    plt.legend()
    plt.savefig('/home/gis/lxh/Model/Adam25/validation_plot_3.png')
    plt.close()
# 运行验证
if __name__ == "__main__":
    validate_model()

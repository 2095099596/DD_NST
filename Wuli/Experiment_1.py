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
np.set_printoptions(threshold=np.inf)  # 设置numpy打印阈值为无限大
from Dataset1 import MultiFileBatchDataset
from Combined import Combined_Dataset3,zero_4d_based_on_a2,custom_collate_fn,Combined_Dataset2,Combined_Dataset9
from Net import MyModel11,MyModel9,MyModel13,MyModel14,MyModel18,MyModel20

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.chdir('/mnt/usb/data/')


directory_path = 'TSA'
# 获取目录下所有符合条件的文件路径
input_paths = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('.nc')]
input_paths.sort()
input_paths = input_paths[4:76]
print(input_paths)
input_variable_name = 'TSA'  # 变量名
input_batch_size = 64  # 批次大小
# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
qie = False
out_dataset1 = MultiFileBatchDataset(input_paths, input_variable_name, input_batch_size, device=device,
                                       apply_mean=False, mean_dims=(1, 2),replace_nan_with_zero=False,
                                       apply_interpolation=True, target_size=(72, 144),qie=qie,
                                       resample_daily=False,var_name='TSA',normalize_skt = True,
                                       time_last= True,skt_std = False,replace_nan_with_zero_0 = True,
                                       file_idx = 0,max = 0,num = [])
# 创建自定义 Dataset
#dataset1 = MultiFileBatchDataset(file_paths, variable_name, batch_size, device=device)

directory_path = 'TSLO'

# 获取目录下所有符合条件的文件路径
input_paths2 = [os.path.join(directory_path, filename)
               for filename in os.listdir(directory_path)
               if filename.endswith('.nc.nc')]
input_paths2.sort()
input_paths2 = input_paths2[4:76]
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
input_paths2 = input_paths2[4:76]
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
input_paths2 = input_paths2[4:76]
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
input_paths2 = input_paths2[4:76]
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
output_paths = output_paths[4:76]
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
    checkpoint_path = '/home/gis/lxh/Model/Adam27/Model_epoch_21.pth'

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    # model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    start_epoch = checkpoint['epoch']
        # 如果保存了学习率，将其恢复
    current_lr = 0.00005 # 从 checkpoint 中读取学习率
    for param_group in optimizer.param_groups:
        param_group['lr'] = current_lr
    # ------------------------------------------------------------------------------------------

    num_epochs = 200  # 减少训练轮数以加快示例速度
    history = {'loss': []}
    batch_interval = 30  # 每 5 个批次输出一次平均损失
    all_batch_losses = []  # 用于存储每个 batch_interval 后的损失

    csv_file_path = '/home/gis/lxh/Model/Adam27/losses.csv'
    # csv_file_path_2 = '/home/gis/lxh/Model/Adam24/losses2.csv'
    '''
    
    '''
    if not os.path.exists(csv_file_path):
        with open(csv_file_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['epoch', 'batch', 'loss'])  # 写入表头
    model.train()
    '''
    
    '''
    if not os.path.exists(csv_file_path):
        with open(csv_file_path, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['epoch', 'batch', 'loss'])  # 写入表头
    model.train()

    for epoch in range(start_epoch, num_epochs):

        epoch_loss = 0.0  # 初始化每个 epoch 的损失
        # epoch_loss2 = 0.0
        batch_count = 0  # 计数器，用于追踪每多少个批次输出一次损失
        per_epoch = 0
        train_combined_dataset.reset_indices()
        for inputs3,inputs5,inputs6,inputs7,targets1,targets2 in train_loader:
            # print('1')
            torch.autograd.set_detect_anomaly(True)
            inputs3,inputs5,inputs6,inputs7,targets1,targets2 = (inputs3.to(device),inputs5.to(device),inputs6.to(device),inputs7.to(device),
                                                                                                 targets1.to(device),targets2.to(device))

            '''
            inputs1, inputs2, inputs3, inputs4, inputs5, inputs6, inputs7
            LHFLX,   PRECC,   Q850,    SHFLX,   U850,    V850,    TAL
            
            
            '''
            inputs = torch.stack([inputs3, inputs5, inputs6, inputs7], dim=2)

            targets = torch.stack([ targets1, targets2], dim=2)

            targets = targets.view(365, 2)
            inputs = inputs.view(-1, 4, 72, 144)  # 或使用 reshape
            # print(inputs.mean(dim=(2,3))[0:30])

            if torch.isnan(inputs).any() or torch.isinf(inputs).any():
                print("Warning: inputs contain NaN or Inf")

            inputs = inputs.float()  # 转成float32
            targets = targets.float()

            optimizer.zero_grad()
            outputs = model(inputs)
            # print(outputs.shape)
            # outputs = outputs.view(365, 2)

            # print(outputs[:,0].mean())
            # print(outputs[:, 1].mean())
            # print(targets[:,0].mean())
            # print(targets[:, 1].mean())
            # print("原始输出形状:", outputs[30:40, :])
            # print(outputs.shape)
            # print(targets.shape)
            # print("原始输出形状:", outputs[30:40,:])

            if torch.isnan(outputs).any() or torch.isinf(outputs).any():
                print("Warning: outputs contain NaN or Inf")
                print(outputs)
            if torch.isnan(targets).any() or torch.isinf(targets).any():
                print("Warning: targets contain NaN or Inf")
                print(targets)

            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

            # loss2 = criterion(outputs2, targets)
            # loss2.backward()
            # optimizer2.step()
            # epoch_loss2 += loss2.item()

            batch_count += 1
            per_epoch += 1

            current_lr = optimizer.param_groups[0]['lr']
            # current_lr2 = optimizer2.param_groups[0]['lr']

            # 每经过 batch_interval 个批次输出一次平均损失
            if batch_count % batch_interval == 0:
                avg_batch_loss = epoch_loss / batch_count  # 当前批次的平均损失
                print(
                    f'Epoch [{epoch + 1}/{num_epochs}], Batch [{per_epoch}/{len(train_loader)}], Average Loss: {avg_batch_loss:.8f}')
                print(
                    f'Epoch [{epoch + 1}/{num_epochs}], Batch [{per_epoch}/{len(train_loader)}], Learning Rate: {current_lr:.8e}')

                # 保存每个 batch_interval 后的损失到 CSV 文件
                with open(csv_file_path, mode='a', newline='') as file:
                    writer = csv.writer(file)
                    writer.writerow([epoch + 1, per_epoch, avg_batch_loss])  # 保存 epoch, batch, loss

                # 重置 epoch_loss 和 batch_count
                # epoch_loss = 0
                # batch_count = 0
                print(f'Model is running on: {next(model.parameters()).device}')
                if torch.cuda.is_available():
                    print(f'GPU Memory Allocated: {torch.cuda.memory_allocated(device) / 1e9} GB')
                    print(f'GPU Memory Cached: {torch.cuda.memory_reserved(device) / 1e9} GB')

            if per_epoch >= max_batches_per_epoch:
                print(f'Epoch [{epoch + 1}/{num_epochs}] ended early at batch {batch_count}/{len(train_loader)}')
                break


        avg_loss = epoch_loss / max_batches_per_epoch  # 当前 epoch 的平均损失
        history['loss'].append(avg_loss)
        print(f'Epoch [{epoch + 1}/{num_epochs}], Train Loss: {avg_loss:.8f}')

        csv_file = '/home/gis/lxh/Model/Adam27/Epoch_losses.csv'
        file_exists = os.path.isfile(csv_file)
        with open(csv_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            # 如果文件不存在，写入表头
            if not file_exists:
                writer.writerow(['epoch', 'train_loss'])
            # 写入当前 epoch 和对应的损失
            writer.writerow([epoch + 1, avg_loss])

        # 调整学习率
        scheduler.step(avg_loss)
        # 保存当前学习率
        current_lr = optimizer.param_groups[0]['lr']


        # 每 1 个 epoch 保存一次模型
        model_save_path = f'/home/gis/lxh/Model/Adam27/Model_epoch_{epoch + 1}.pth'
        torch.save({
            'epoch': epoch + 1,  # 保存当前 epoch
            'model_state_dict': model.state_dict(),  # 保存模型的权重
            'optimizer_state_dict': optimizer.state_dict(),  # 保存优化器的状态
            'history': history,  # 保存损失历史
            'lr': current_lr  # 保存当前学习率
        }, model_save_path)
        print(f'Model for epoch {epoch + 1} saved at {model_save_path}')

        # if torch.cuda.is_available():0
        #    print(f'GPU Memory Allocated: {torch.cuda.memory_allocated(device) / 1e9} GB')
        #    print(f'GPU Memory Cached: {torch.cuda.memory_reserved(device) / 1e9} GB')

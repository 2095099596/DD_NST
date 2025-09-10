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

from Dataset1 import MultiFileBatchDataset, MultiFileBatchDatasetERA5, MultiFileBatchDatasetBiao
from Combined import Combined_Dataset3, zero_4d_based_on_a2, custom_collate_fn, Combined_Dataset2, Combined_Dataset1
from Net import MyModel11, MyModel9, MyModel13, MyModel14
from scipy.signal import butter, filtfilt

import os
import xarray as xr
import torch
import pandas as pd
from lanczos import lanczos, butter_lowpass, butter_bandpass, butter_highpass


def binning_perc(x, y, min, max, intv):
    '''
    Function for binning for percentile
    x: 1d array
    y: 1d array
    min: minimum
    max: maximum
    intv: interval (percentile)

    return: binned data [2,n_bin]
    '''

    # compute percentile of dat1
    rank = np.argsort(x)  # 对x进行一个排序
    # print(x[114900:])
    tdim = len(x)  # 计算这个数组里面的长度 敏感区域里面有多少的栅格点

    # make bin list
    n_bin = int((max - min) / intv) + 1  # 边界 最小边界为2.5 最大为97.5 每次增加5 需要增加20次 计算20次
    bin_list = []
    for i in range(n_bin):
        loc = rank[int((min + (i * intv)) / 100 * tdim) - 1]
        bin_list = np.append(bin_list, x[loc])

    n_bin += 1

    # binning
    dat_bin = np.zeros((2, n_bin))
    for i in range(n_bin):

        if i == 0:
            bin = bin_list[i]
            loc = np.argwhere(x >= bin).reshape(-1)

        elif i < (n_bin - 1):
            bin1 = bin_list[i - 1]
            bin2 = bin_list[i]
            loc1 = np.argwhere(x < bin1).reshape(-1)
            loc2 = np.argwhere(x >= bin2).reshape(-1)
            loc = np.append(loc1, loc2)

        elif i == (n_bin - 1):
            bin = bin_list[i - 1]
            loc = np.argwhere(x <= bin).reshape(-1)

        tmp1 = np.delete(x, loc)
        tmp2 = np.delete(y, loc)

        if len(tmp1) == 0:
            dat_bin[0, i] = 0
            dat_bin[1, i] = 0
        else:
            dat_bin[0, i] = np.mean(tmp1)
            dat_bin[1, i] = np.mean(tmp2)

        dat_bin[0, i] = np.mean(tmp1)
        dat_bin[1, i] = np.mean(tmp2)

    return dat_bin


def lon_to_xdim(lon_st, lon_nd, lon_int=2.5, lon_init=0.0):
    x_st = int(((lon_st - lon_init) / lon_int))
    x_nd = int(((lon_nd - lon_init) / lon_int) + 1)

    return x_st, x_nd


# ===========================================================================
# Function for converting latitude to Y-dimension
# ===========================================================================
def lat_to_ydim(lat_st, lat_nd, lat_int=2.5, lat_init=-90.0):
    y_st = int((lat_st - lat_init) / lat_int)
    y_nd = int(((lat_nd - lat_init) / lat_int) + 1)

    return y_st, y_nd


def crop_area(dat, lon1, lon2, lat1, lat2):
    # print(dat.shape)

    # crop [14965,55,160] -> [14965,ydim,xdim]
    x1, x2 = lon_to_xdim(lon1, lon2, 2.5, 0)
    y1, y2 = lat_to_ydim(lat1, lat2, 1.875, -60)
    dat_crop = dat[:, y1:y2, x1:x2]
    # print(dat_crop.shape)

    # flatten [14965,ydim,xdim] -> [14965*ydim*xdim]
    dat_crop = dat_crop.reshape(-1)
    # print(dat_crop.shape)

    return dat_crop


ds = xr.open_dataset('/mnt/hdb/LXH/Jieguo/Fig2/Occlusion_ERA5_77.nc')
Era5 = ds['output'][:41*365,:,:]

ds = xr.open_dataset('/mnt/hdb/LXH/Jieguo/Fig2/Occlusion_MERRA_77.nc')
Merra2 = ds['output'][:41*365,:,:]

ds = xr.open_dataset('/mnt/hdb/LXH/Jieguo/Fig2/Era5_tas_43.nc')
Era5_inputs1 = ds['inputs1'][:41*365,:,:]

ds = xr.open_dataset('/mnt/hdb/LXH/Jieguo/Fig2/Era5_tsl_43.nc')
Era5_inputs2 = ds['inputs2'][:41*365,:,:]

ds = xr.open_dataset('/mnt/hdb/LXH/Jieguo/Fig2/Merra2_tas_45.nc')
Merra2_inputs1 = ds['inputs1'][2*365:43*365,:,:]

ds = xr.open_dataset('/mnt/hdb/LXH/Jieguo/Fig2/Merra2_tsl_45.nc')
Merra2_inputs2 = ds['inputs2'][2*365:43*365,:,:]

print(Era5_inputs1.shape)
print(Era5_inputs2.shape)

print(Merra2_inputs1.shape)
print(Merra2_inputs2.shape)

print(Era5.shape)
print(Merra2.shape)

'''
Era5是低通滤波得到的7*7敏感度分析结果  (14965, 72, 144) 1982-2022

Merra2是低通滤波得到的7*7敏感度分析结果  (14965, 72, 144) 1982 2022
'''

print(Era5_inputs1.shape)
print(Era5_inputs2.shape)

print(Merra2_inputs1.shape)
print(Merra2_inputs2.shape)

print(Era5.shape)
print(Merra2.shape)

Era5_tas = Era5_inputs1[:,:,:].values
Era5_tsl = Era5_inputs2[:,:,:].values

Merra2_tas = Merra2_inputs1[:,:,:].values
Merra2_tsl = Merra2_inputs2[:,:,:].values

Era5_dd = Era5.values  # xarray.DataArray 转 numpy
Merra2_dd = Merra2.values  # xarray.DataArray 转 numpy

# Era5_tas = Era5_tas.cpu().numpy()  # GPU Tensor 转 CPU numpy
# Era5_tsl = Era5_tsl.cpu().numpy()  # GPU Tensor 转 CPU numpy
#
# Merra2_tas = Merra2_tas.cpu().numpy()  # GPU Tensor 转 CPU numpy
# Merra2_tsl = Merra2_tsl.cpu().numpy()  # GPU Tensor 转 CPU numpy

print(Era5_tas.shape)
print(Era5_tsl.shape)

print(Merra2_tas.shape)
print(Merra2_tsl.shape)

print(Era5_dd.shape)
print(Merra2_dd.shape)

'''
正确结果应该为 (14965, 72, 144) 
'''

area = dict()
# area[0,0] = [299,320, -18, 2]
area[0,0] = [40,86, 65, 75]


area[1,0] = [135,210, 60, 75]

area[2,0] = [100, 120, 65, 75]

area[3,0] = [230, 305,50, 75]
'''
自己的研究区域
'''

Era5_dd_crop, Era5_tas_crop, Era5_tsl_crop = [], [], []
Era5_bins_dd_tas, Era5_bins_dd_tsl = [], []
for i in range(4):

    if i == 0:
        n_area = 1
    elif i == 1:
        n_area = 1
    elif i == 2:
        n_area = 1
    elif i == 3:
        n_area = 1
    for j in range(n_area):
            lon1, lon2, lat1, lat2 = area[i, j]
            tmp1 = crop_area(Era5_dd, lon1, lon2, lat1, lat2)
            tmp2 = crop_area(Era5_tas, lon1, lon2, lat1, lat2)
            tmp3 = crop_area(Era5_tsl, lon1, lon2, lat1, lat2)
            tmp1_nonzero = tmp1[(tmp1 != 0) & (tmp2 != 0) & (tmp3 != 0)]
            tmp2_nonzero = tmp2[(tmp1 != 0) & (tmp2 != 0) & (tmp3 != 0)]
            tmp3_nonzero = tmp3[(tmp1 != 0) & (tmp2 != 0) & (tmp3 != 0)]
            # print('11111')
            print(tmp1_nonzero.shape)
            print(tmp2_nonzero.shape)
            print(tmp3_nonzero.shape)
            # print(tmp1!=0)

            Era5_dd_crop = np.append(Era5_dd_crop, tmp1_nonzero)
            Era5_tas_crop = np.append(Era5_tas_crop, tmp2_nonzero)
            Era5_tsl_crop = np.append(Era5_tsl_crop, tmp3_nonzero)

    tmp1 = binning_perc(Era5_tas_crop, Era5_dd_crop, 5, 95, 5)
    tmp2 = binning_perc(Era5_tsl_crop, Era5_dd_crop, 5, 95, 5)
    Era5_bins_dd_tas = np.append(Era5_bins_dd_tas, tmp1)
    Era5_bins_dd_tsl = np.append(Era5_bins_dd_tsl, tmp2)


Era5_bins_dd_tas = Era5_bins_dd_tas.reshape(4, 2, -1)
Era5_bins_dd_tsl = Era5_bins_dd_tsl.reshape(4, 2, -1)

Era5_bins_dd_tas_bin = Era5_bins_dd_tas.shape[2]
Era5_bins_dd_tsl_bin = Era5_bins_dd_tsl.shape[2]


for i in range(4):
        loc = np.argsort(np.abs(Era5_bins_dd_tas[i, 0, :]))[0]

        refer_cnn1 = Era5_bins_dd_tas[i, 1, loc]
        refer_cnn2 = Era5_bins_dd_tsl[i, 1, loc]
        # print(refer_cnn1)

        Era5_bins_dd_tas[i, 1, :] = Era5_bins_dd_tas[i, 1, :] - refer_cnn1
        Era5_bins_dd_tsl[i, 1, :] = Era5_bins_dd_tsl[i, 1, :] - refer_cnn2

print(Era5_bins_dd_tas.shape)
print(Era5_bins_dd_tsl.shape)

Era5_bins_dd_tas1 = Era5_bins_dd_tas[:,1,:]
Era5_bins_dd_tsl1 = Era5_bins_dd_tsl[:,1,:]
bins_dd_ = (Era5_bins_dd_tas1 + Era5_bins_dd_tsl1)/2

import matplotlib.pyplot as plt
import matplotlib as mpl

for i in range(4):

    plt.subplot(2, 2, i + 1)

    x = np.arange(2.5, 97.501, 5)

    line1 = plt.plot(x, bins_dd_[i] * 100, 'tab:green')
    plt.setp(line1, linewidth=1.0, marker='o', markersize=2.0, zorder=6)

    # line2 = plt.plot(x, Era5_bins_dd_tsl1[i]*5000, 'black')
    # plt.setp(line2,linewidth=1.0, marker='v', linestyle='-', markersize=2.0, zorder=5)

    plt.xticks([10, 20, 30, 40, 50, 60, 70, 80, 90])
    plt.tick_params(labelsize=6, direction='out', length=1.5, width=0.4)

    if i == 0:
        plt.xlim([2.5, 97.5])
        plt.ylim([-2, 2])
    elif i == 1:
        plt.xlim([2.5, 97.5])
        plt.ylim([-2, 2])
    elif i == 2:
        plt.xlim([2.5, 97.5])
        plt.ylim([-2, 2])
    elif i == 3:
        plt.xlim([2.5, 97.5])
        plt.ylim([-2, 2])

    plt.ylabel(r'Occlusion sensitivity (10$^{-3}$)', fontsize=7)

    # plt.xlabel('HF PRCP (percentile)', fontsize=7)

    plt.axhline(0, linewidth=0.5, color='black', linestyle='--')
    plt.axvline(50, linewidth=0.5, color='black', linestyle='--')

    if i == 0:
        plt.legend(bbox_to_anchor=[0.9, 1], labels=['DD_NST'], loc='upper right', prop={'size': 6}, ncol=1,
                   frameon=False)
    else:
        # plt.legend([line1[0],line2[0]], ['DD', 'Reg.'], loc='upper right', prop={'size':6}, ncol=1, frameon=False)
        plt.legend([line1[0]], ['DD_NST'], bbox_to_anchor=[0.4, 1], loc='upper right', prop={'size': 6}, ncol=1,
                   frameon=False)
    if i == 0:
        plt.savefig('/home/gis/lxh/结果图/FigS3a.png', dpi=300)
    if i == 1:
        plt.savefig('/home/gis/lxh/结果图/FigS3b.png', dpi=300)
    if i == 2:
        plt.savefig('/home/gis/lxh/结果图/FigS3c.png', dpi=300)
    if i == 3:
        plt.savefig('/home/gis/lxh/结果图/FigS3d.png', dpi=300)



    plt.show()


# Era5_pdf = np.append(Era5_tas, Era5_tsl, axis=0)
# Era5_pdf = Era5_pdf.reshape(2,14965, 72, 144)
# Era5_pdf.shape
#
#
# def compute_bin_list(x, mini, maxi, intv):
#     # compute percentile
#     rank = np.argsort(x)
#     tdim = len(x)
#
#     # make bin list
#     n_bin = int((maxi - mini) / intv) + 1
#     bin_list = []
#     for i in range(n_bin):
#         loc = rank[int((mini + (i * intv)) / 100 * tdim) - 1]
#         bin_list = np.append(bin_list, x[loc])
#
#     return bin_list
#
#
# def crop_area(dat, lon1, lon2, lat1, lat2):
#     # crop [2,14965,55,160] -> [2,14965,ydim,xdim]
#     x1, x2 = lon_to_xdim(lon1, lon2, 2.5, 0)
#     y1, y2 = lat_to_ydim(lat1, lat2, 1.875, -60)
#     dat_crop = np.array(dat[:, :, y1:y2, x1:x2])
#
#     # flatten [2,14965,ydim,xdim] -> [2,14965,ydim*xdim]
#     dat_crop = dat_crop.reshape(2, 14965, -1)
#
#     return dat_crop
#
#
# def compute_pdf(x, bin_list):
#     n_bin = len(bin_list) + 1
#
#     # compute PDF
#     pdf = np.zeros((n_bin))
#     for i in range(n_bin):
#
#         if i == 0:
#             pdf[i] = ((x < bin_list[i])).sum()
#
#         elif i < (n_bin - 1):
#             pdf[i] = ((x >= bin_list[i - 1]) & (x < bin_list[i])).sum()
#
#         elif i == (n_bin - 1):
#             pdf[i] = ((x > bin_list[i - 1])).sum()
#
#     total = np.sum(pdf)
#     pdf = pdf / total * 100
#
#     return pdf
#
#
# area = dict()
# # area[0,0] = [299,320, -18, 2]
# area[0,0] = [40,86, 65, 75]
#
#
# area[1,0] = [135,210, 60, 75]
#
# area[2,0] = [100, 120, 65, 75]
#
# area[3,0] = [230, 305,50, 75]
# '''
# 自己的研究区域
# '''
#
# Era5_pdf1 = []
# Era5_pdf2 = []
# for i in range(4):
#
#     if i == 0:
#         n_area = 1
#     elif i == 1:
#         n_area = 1
#     elif i == 2:
#         n_area = 1
#     elif i == 3:
#         n_area = 1
#
#     for j in range(n_area):
#
#         lon1, lon2, lat1, lat2 = area[i, j]
#         tmp1 = crop_area(Era5_pdf, lon1, lon2, lat1, lat2)
#         mask = ~(np.any(tmp1 == 0, axis=(0, 1)))  # mask为True表示该维度没有0
#         # mask = ~(np.all(tmp1 == 0, axis=(0, 1)))  # mask为True表示该维度不全为0
#         tmp1_nonzero = tmp1[:, :, mask]
#
#         if j == 0:
#             Era5_crop = np.array(tmp1_nonzero)
#         else:
#             Era5_crop = np.append(Era5_crop, tmp1_nonzero, axis=2)
#
#         del tmp1_nonzero
#
#     Era5_crop = Era5_crop.reshape(2, 41, 365, -1)
#
#     bin_list1 = compute_bin_list(Era5_crop[0].reshape(-1), 10, 90, 10)
#     bin_list2 = compute_bin_list(Era5_crop[1].reshape(-1), 10, 90, 10)
#
#     # compute PDF for total period (i.e., 1980-2020)
#     pdf_tot1 = compute_pdf(Era5_crop[0].reshape(-1), bin_list=bin_list1)
#     pdf_tot2 = compute_pdf(Era5_crop[1].reshape(-1), bin_list=bin_list2)
#     print(pdf_tot1)
#
#     for j in range(4):
#
#         if j == 0:
#             tmp2 = compute_pdf(Era5_crop[0, 0:11].reshape(-1), bin_list=bin_list1)
#             tmp3 = compute_pdf(Era5_crop[1, 0:11].reshape(-1), bin_list=bin_list2)
#
#         else:
#             tmp2 = compute_pdf(Era5_crop[0, 1 + j * 10:11 + j * 10].reshape(-1), bin_list=bin_list1)
#             tmp3 = compute_pdf(Era5_crop[1, 1 + j * 10:11 + j * 10].reshape(-1), bin_list=bin_list2)
#
#             # compute PDF ratio (PDF of each decade / PDF of total period)
#         Era5_pdf1 = np.append(Era5_pdf1, tmp2 / pdf_tot1)
#         Era5_pdf2 = np.append(Era5_pdf2, tmp3 / pdf_tot2)
#
#
# Era5_pdf1 = Era5_pdf1.reshape(4,4,-1)
# Era5_pdf2 = Era5_pdf2.reshape(4,4,-1)
# Era5_pdf = (Era5_pdf1 + Era5_pdf2) / 2
#
# for i in range(4):
#
#     plt.subplot(2, 2, i + 1)
#     x = np.arange(5, 95.001, 10)
#
#     col_list = ['lightsalmon', 'orangered', 'tab:red', 'darkred']
#
#     colors = plt.cm.RdYlBu_r(np.linspace(0, 1, 20))
#     col_loc = [0, 4, 15, 19]
#
#     for j in range(4):
#         line1 = plt.plot(x, Era5_pdf[i, j], color=colors[col_loc[j]])
#         plt.setp(line1, linewidth=1.2, marker='o', markersize=0, zorder=5)
#
#     plt.xticks([10, 20, 30, 40, 50, 60, 70, 80, 90])
#     plt.tick_params(labelsize=6, direction='out', length=1.5, width=0.4)
#
#     plt.xlim([5, 95])
#     plt.ylim([0.75, 1.25])
#
#     # if i == 0:
#     #     plt.title('c', fontsize=8, x=-0.11, y=0.97, ha='left', weight='bold')
#     # elif i == 1:
#     #     plt.title('d', fontsize=8, x=-0.11, y=0.97, ha='left', weight='bold')
#     #
#
#     plt.ylabel('PDF ratio (each decade / all)', fontsize=7)
#     # plt.xlabel('HF PRCP (percentile)', fontsize=7)
#
#     plt.legend(['1982s', '1992s', '2002s', '2012s'], loc='upper right', prop={'size': 6}, ncol=2, frameon=False)
#
#     plt.axhline(1, linewidth=0.5, color='black', linestyle='--')
#     plt.axvline(50, linewidth=0.5, color='black', linestyle='--')
#
#     if i == 0:
#         plt.savefig('/home/gis/lxh/结果图/FigS3e.png', dpi=300)
#     if i == 1:
#         plt.savefig('/home/gis/lxh/结果图/FigS3f.png', dpi=300)
#     if i == 2:
#         plt.savefig('/home/gis/lxh/结果图/FigS3g.png', dpi=300)
#     if i == 3:
#         plt.savefig('/home/gis/lxh/结果图/FigS3h.png', dpi=300)
#
#     plt.show()
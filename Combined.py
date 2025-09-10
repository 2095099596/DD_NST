import torch
from torch.utils.data import Dataset
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
import matplotlib.pyplot as plt
def zero_4d_based_on_a2(a_4d, b_4d):
    """
    四维矩阵操作（例如形状为 [batch, channel, height, width]）
    参数：
        a_4d : ndarray，四维数组
        b_4d : ndarray，四维数组，与a_4d形状相同
    返回：
        修改后的b_4d
    """
    assert a_4d.shape == b_4d.shape, "形状必须一致"
    mask = (a_4d == 0)
    b_4d[mask] = 0
    return b_4d

class Combined_Dataset9(Dataset):
    def __init__(self, dataset1, dataset2, dataset5, dataset7, dataset8, dataset9, transform=None):
        self.dataset1 = dataset1
        self.dataset2 = dataset2
        # self.dataset3 = dataset3
        #  self.dataset4 = dataset4
        self.dataset5 = dataset5
        # self.dataset6 = dataset6
        self.dataset7 = dataset7
        self.dataset8 = dataset8
        self.dataset9 = dataset9
        self.transform = transform
        self.length = min(len(dataset1), len(dataset2),len(dataset5),len(dataset7),len(dataset8),len(dataset9))  # 取三个数据集最小长度

    def reset_indices(self):
        """重置内部数据集的索引"""
        if hasattr(self.dataset1, 'reset_indices'):
            self.dataset1.reset_indices()
        if hasattr(self.dataset2, 'reset_indices'):
            self.dataset2.reset_indices()
        # if hasattr(self.dataset3, 'reset_indices'):
        #     self.dataset3.reset_indices()
        # if hasattr(self.dataset4, 'reset_indices'):
        #     self.dataset4.reset_indices()
        if hasattr(self.dataset5, 'reset_indices'):
            self.dataset5.reset_indices()
        # if hasattr(self.dataset6, 'reset_indices'):
        #     self.dataset6.reset_indices()
        if hasattr(self.dataset7, 'reset_indices'):
            self.dataset7.reset_indices()
        if hasattr(self.dataset8, 'reset_indices'):
            self.dataset8.reset_indices()
        if hasattr(self.dataset9, 'reset_indices'):
            self.dataset9.reset_indices()

    def __len__(self):
        return self.length


    def __getitem__(self, idx):
        try:
            targets1 = self.dataset1[idx]
            targets2 = self.dataset2[idx]
            # inputs1 = self.dataset3[idx]
            # inputs2 = self.dataset4[idx]
            inputs3 = self.dataset5[idx]
            # inputs4 = self.dataset6[idx]
            inputs5 = self.dataset7[idx]
            inputs6 = self.dataset8[idx]
            inputs7 = self.dataset9[idx]
        except IndexError as e:
            print(f"IndexError at index {idx}: {e}")
            return None, None, None  # 返回空数据或其他默认值

        # 将输入数据移到设备

        # print(inputs1.shape,inputs2.shape,targets.shape)

        # print('5')

        targets1 = targets1.to(device)
        targets2 = targets2.to(device)
        # inputs1 = inputs1.to(device)
        # inputs2 = inputs2.to(device)
        inputs3 = inputs3.to(device)
        # inputs4 = inputs4.to(device)
        inputs5 = inputs5.to(device)
        inputs6 = inputs6.to(device)
        # inputs7 = inputs7.to(device)

        # 计算 inputs1 和 inputs2 的差
        # print(inputs1.shape)
        # print(inputs7.shape)


        # slice_0 = inputs1[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_0, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('Slice 3 visualization')
        # plt.show()

        # inputs1 = zero_4d_based_on_a2(inputs7, inputs1)
        # inputs2 = zero_4d_based_on_a2(inputs7, inputs2)
        inputs3 = zero_4d_based_on_a2(inputs7, inputs3)
        # inputs4 = zero_4d_based_on_a2(inputs7, inputs4)
        inputs5 = zero_4d_based_on_a2(inputs7, inputs5)
        inputs6 = zero_4d_based_on_a2(inputs7, inputs6)
        targets1 = zero_4d_based_on_a2(inputs7, targets1)
        targets1 = torch.mean(targets1, dim=(1, 2))
        # inputs1 = zero_4d_based_on_a2(inputs7, inputs1)
        # print(inputs1[0, 24:50, :])
        # print(targets[24:50])
        # inputs2,inputs1=zeros_to_nan(inputs2,inputs1)

        # print(diff.shape)

        # slice_1 = inputs1[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_1, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('Slice 0 visualization')
        # plt.show()
        #
        # slice_2 = inputs2[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_2, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('slice_2 visualization')
        # plt.show()
        # #
        # slice_3 = inputs3[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_3, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('slice_2 visualization')
        # plt.show()
        #
        # slice_4 = inputs4[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_4, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('Slice 0 visualization')
        # plt.show()
        #
        # slice_5 = inputs5[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_5, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('slice_2 visualization')
        # plt.show()
        # #
        # slice_6 = inputs6[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_6, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('slice_2 visualization')
        # plt.show()

        # 进行归一化

        return inputs3,inputs5,inputs6,inputs7,targets1,targets2


class Combined_Dataset9_(Dataset):
    def __init__(self, dataset1, dataset2, dataset5, dataset7, dataset8, dataset9,dataset10 ,transform=None):
        self.dataset1 = dataset1
        self.dataset2 = dataset2
        # self.dataset3 = dataset3
        #  self.dataset4 = dataset4
        self.dataset5 = dataset5
        # self.dataset6 = dataset6
        self.dataset7 = dataset7
        self.dataset8 = dataset8
        self.dataset9 = dataset9
        self.dataset10 = dataset10
        self.transform = transform
        self.length = min(len(dataset1), len(dataset2),len(dataset5),len(dataset7),len(dataset8),len(dataset9))  # 取三个数据集最小长度

    def reset_indices(self):
        """重置内部数据集的索引"""
        if hasattr(self.dataset1, 'reset_indices'):
            self.dataset1.reset_indices()
        if hasattr(self.dataset2, 'reset_indices'):
            self.dataset2.reset_indices()
        # if hasattr(self.dataset3, 'reset_indices'):
        #     self.dataset3.reset_indices()
        # if hasattr(self.dataset4, 'reset_indices'):
        #     self.dataset4.reset_indices()
        if hasattr(self.dataset5, 'reset_indices'):
            self.dataset5.reset_indices()
        # if hasattr(self.dataset6, 'reset_indices'):
        #     self.dataset6.reset_indices()
        if hasattr(self.dataset7, 'reset_indices'):
            self.dataset7.reset_indices()
        if hasattr(self.dataset8, 'reset_indices'):
            self.dataset8.reset_indices()
        if hasattr(self.dataset9, 'reset_indices'):
            self.dataset9.reset_indices()
        if hasattr(self.dataset10, 'reset_indices'):
            self.dataset10.reset_indices()

    def __len__(self):
        return self.length


    def __getitem__(self, idx):
        try:
            targets1 = self.dataset1[idx]
            targets2 = self.dataset2[idx]
            # inputs1 = self.dataset3[idx]
            # inputs2 = self.dataset4[idx]
            inputs3 = self.dataset5[idx]
            # inputs4 = self.dataset6[idx]
            inputs5 = self.dataset7[idx]
            inputs6 = self.dataset8[idx]
            inputs7 = self.dataset9[idx]
            inputs8 = self.dataset10[idx]
        except IndexError as e:
            print(f"IndexError at index {idx}: {e}")
            return None, None, None  # 返回空数据或其他默认值

        # 将输入数据移到设备

        # print(inputs1.shape,inputs2.shape,targets.shape)

        # print('5')

        targets1 = targets1.to(device)
        targets2 = targets2.to(device)
        # inputs1 = inputs1.to(device)
        # inputs2 = inputs2.to(device)
        inputs3 = inputs3.to(device)
        # inputs4 = inputs4.to(device)
        inputs5 = inputs5.to(device)
        inputs6 = inputs6.to(device)
        inputs7 = inputs7.to(device)
        inputs8 = inputs8.to(device)

        # 计算 inputs1 和 inputs2 的差
        # print(inputs1.shape)
        # print(inputs7.shape)


        # slice_0 = inputs1[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_0, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('Slice 3 visualization')
        # plt.show()

        # inputs1 = zero_4d_based_on_a2(inputs7, inputs1)
        # inputs2 = zero_4d_based_on_a2(inputs7, inputs2)
        inputs3 = zero_4d_based_on_a2(inputs7, inputs3)
        # inputs4 = zero_4d_based_on_a2(inputs7, inputs4)
        inputs5 = zero_4d_based_on_a2(inputs7, inputs5)
        inputs6 = zero_4d_based_on_a2(inputs7, inputs6)
        targets1 = zero_4d_based_on_a2(inputs7, targets1)
        targets1 = torch.mean(targets1, dim=(1, 2))
        inputs7 = (inputs7+inputs8)/2
        # inputs1 = zero_4d_based_on_a2(inputs7, inputs1)
        # print(inputs1[0, 24:50, :])
        # print(targets[24:50])
        # inputs2,inputs1=zeros_to_nan(inputs2,inputs1)

        # print(diff.shape)

        # slice_1 = inputs1[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_1, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('Slice 0 visualization')
        # plt.show()
        #
        # slice_2 = inputs2[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_2, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('slice_2 visualization')
        # plt.show()
        # #
        # slice_3 = inputs3[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_3, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('slice_2 visualization')
        # plt.show()
        #
        # slice_4 = inputs4[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_4, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('Slice 0 visualization')
        # plt.show()
        #
        # slice_5 = inputs5[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_5, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('slice_2 visualization')
        # plt.show()
        # #
        # slice_6 = inputs6[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_6, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('slice_2 visualization')
        # plt.show()

        # 进行归一化

        return inputs3,inputs5,inputs6,inputs7,targets1,targets2



class Combined_Dataset10(Dataset):
    def __init__(self, dataset1, dataset2,dataset3, dataset4,dataset5, dataset6,dataset7, dataset8, dataset9, transform=None):
        self.dataset1 = dataset1
        self.dataset2 = dataset2
        self.dataset3 = dataset3
        self.dataset4 = dataset4
        self.dataset5 = dataset5
        self.dataset6 = dataset6
        self.dataset7 = dataset7
        self.dataset8 = dataset8
        self.dataset9 = dataset9
        self.transform = transform
        self.length = min(len(dataset1), len(dataset2),len(dataset5),len(dataset7),len(dataset8),len(dataset9))  # 取三个数据集最小长度

    def reset_indices(self):
        """重置内部数据集的索引"""
        if hasattr(self.dataset1, 'reset_indices'):
            self.dataset1.reset_indices()
        if hasattr(self.dataset2, 'reset_indices'):
            self.dataset2.reset_indices()
        if hasattr(self.dataset3, 'reset_indices'):
            self.dataset3.reset_indices()
        if hasattr(self.dataset4, 'reset_indices'):
            self.dataset4.reset_indices()
        if hasattr(self.dataset5, 'reset_indices'):
            self.dataset5.reset_indices()
        if hasattr(self.dataset6, 'reset_indices'):
            self.dataset6.reset_indices()
        if hasattr(self.dataset7, 'reset_indices'):
            self.dataset7.reset_indices()
        if hasattr(self.dataset8, 'reset_indices'):
            self.dataset8.reset_indices()
        if hasattr(self.dataset9, 'reset_indices'):
            self.dataset9.reset_indices()

    def __len__(self):
        return self.length


    def __getitem__(self, idx):
        try:
            targets1 = self.dataset1[idx]
            targets2 = self.dataset2[idx]
            inputs1 = self.dataset3[idx]
            inputs2 = self.dataset4[idx]
            inputs3 = self.dataset5[idx]
            inputs4 = self.dataset6[idx]
            inputs5 = self.dataset7[idx]
            inputs6 = self.dataset8[idx]
            inputs7 = self.dataset9[idx]
        except IndexError as e:
            print(f"IndexError at index {idx}: {e}")
            return None, None, None  # 返回空数据或其他默认值

        # 将输入数据移到设备

        # print(inputs1.shape,inputs2.shape,targets.shape)

        # print('5')

        targets1 = targets1.to(device)
        targets2 = targets2.to(device)
        inputs1 = inputs1.to(device)
        inputs2 = inputs2.to(device)
        inputs3 = inputs3.to(device)
        inputs4 = inputs4.to(device)
        inputs5 = inputs5.to(device)
        inputs6 = inputs6.to(device)
        inputs7 = inputs7.to(device)

        # 计算 inputs1 和 inputs2 的差
        # print(inputs1.shape)
        # print(inputs7.shape)


        # slice_0 = inputs1[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_0, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('Slice 3 visualization')
        # plt.show()

        inputs1 = zero_4d_based_on_a2(inputs7, inputs1)
        inputs2 = zero_4d_based_on_a2(inputs7, inputs2)
        inputs3 = zero_4d_based_on_a2(inputs7, inputs3)
        inputs4 = zero_4d_based_on_a2(inputs7, inputs4)
        inputs5 = zero_4d_based_on_a2(inputs7, inputs5)
        inputs6 = zero_4d_based_on_a2(inputs7, inputs6)
        # inputs1 = zero_4d_based_on_a2(inputs7, inputs1)
        # print(inputs1[0, 24:50, :])
        # print(targets[24:50])
        # inputs2,inputs1=zeros_to_nan(inputs2,inputs1)


        # 进行归一化

        return inputs1,inputs2,inputs3,inputs4,inputs5,inputs6,inputs7,targets1,targets2

class Combined_Dataset3(Dataset):
    def __init__(self, dataset1, dataset2, dataset3, transform=None):
        self.dataset1 = dataset1
        self.dataset2 = dataset2
        self.dataset3 = dataset3
        self.transform = transform
        self.length = min(len(dataset1), len(dataset2), len(dataset3))  # 取三个数据集最小长度

    def reset_indices(self):
        """重置内部数据集的索引"""
        if hasattr(self.dataset1, 'reset_indices'):
            self.dataset1.reset_indices()
        if hasattr(self.dataset2, 'reset_indices'):
            self.dataset2.reset_indices()
        if hasattr(self.dataset3, 'reset_indices'):
            self.dataset3.reset_indices()

    def __len__(self):
        return self.length


    def __getitem__(self, idx):
        try:
            inputs1 = self.dataset1[idx]
            inputs2 = self.dataset2[idx]
            targets = self.dataset3[idx]
        except IndexError as e:
            print(f"IndexError at index {idx}: {e}")
            return None, None, None  # 返回空数据或其他默认值

        # 将输入数据移到设备

        # print(inputs1.shape,inputs2.shape,targets.shape)

        # print('5')

        inputs1 = inputs1.to(device)
        inputs2 = inputs2.to(device)
        targets = targets.to(device)

        # 计算 inputs1 和 inputs2 的差
        # print(inputs1.shape)
        # print(inputs2.shape)

        # slice_0 = inputs1[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_0, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('Slice 3 visualization')
        # plt.show()

        inputs1 = zero_4d_based_on_a2(inputs2, inputs1)
        # print(inputs1[0, 24:50, :])
        # print(targets[24:50])
        # inputs2,inputs1=zeros_to_nan(inputs2,inputs1)
        diff = inputs1 - inputs2
        # print(diff.shape)

        # slice_0 = inputs1[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_0, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('Slice 0 visualization')
        # plt.show()
        #
        # slice_2 = inputs2[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_2, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('slice_2 visualization')
        # plt.show()

        # 进行归一化
        normalized_diff = diff
        return inputs1,inputs2,targets


class Combined_Dataset2(Dataset):
    def __init__(self, dataset1, dataset2, transform=None):
        self.dataset1 = dataset1
        self.dataset2 = dataset2
        # self.dataset3 = dataset3
        self.transform = transform
        self.length = min(len(dataset1), len(dataset2))  # 取三个数据集最小长度

    def __len__(self):
        return self.length
    def __getitem__(self, idx):
        try:
            inputs1 = self.dataset1[idx]
            inputs2 = self.dataset2[idx]
            # targets = self.dataset3[idx]
        except IndexError as e:
            print(f"IndexError at index {idx}: {e}")
            return None, None, None  # 返回空数据或其他默认值

        # slice_0 = inputs1[0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_0, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('Slice 3 visualization')
        # plt.show()

        # slice_0 = inputs1[0,0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_0, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('Slice 0 visualization')
        # plt.show()
        # #
        # slice_2 = inputs2[0,0, :, :].cpu().numpy()  # 转成numpy数组方便matplotlib使用
        # # 可视化
        # plt.imshow(slice_2, cmap='viridis')  # 你可以换成 'gray' 或其他colormap
        # plt.colorbar()
        # plt.title('slice_2 visualization')
        # plt.show()

        inputs1 = zero_4d_based_on_a2(inputs2, inputs1)

        inputs1 = inputs1.to(device)
        inputs2 = inputs2.to(device)

        # print(inputs1.shape)
        # print(inputs2.shape)
        #


        return inputs1,inputs2



class Combined_Dataset1(Dataset):
    def __init__(self, dataset1, transform=None):
        self.dataset1 = dataset1
        self.transform = transform
        self.length = len(dataset1) # 取三个数据集最小长度

    def __len__(self):
        return self.length
    def __getitem__(self, idx):

        inputs1 = self.dataset1[idx]
        inputs1 = inputs1.to(device)
        diff = inputs1
        return diff

import torch

import torch
from torch.utils.data import Dataset


class Combined_Dataset4(Dataset):
    def __init__(self, dataset1, dataset2, dataset3, transform=None):
        self.dataset1 = dataset1
        self.dataset2 = dataset2
        self.dataset3 = dataset3
        self.transform = transform
        self.length = min(len(dataset1), len(dataset2), len(dataset3))  # 取三个数据集最小长度

    def __len__(self):
        return self.length

    def normalize(self, sample):
        """将样本归一化到 [0, 1] 的范围."""
        if sample is None:
            return None
        sample_min = sample.min()
        sample_max = sample.max()
        normalized_sample = (sample - sample_min) / (sample_max - sample_min)
        return normalized_sample

    def __getitem__(self, idx):
        try:
            inputs1 = self.dataset1[idx]
            inputs2 = self.dataset2[idx]
            targets = self.dataset3[idx]
        except IndexError as e:
            print(f"IndexError at index {idx}: {e}")
            return None, None, None  # 返回空数据或其他默认值

        # 将输入数据移到设备
        inputs1 = inputs1.to(device)
        inputs2 = inputs2.to(device)
        targets = targets.to(device)
        # 计算 inputs1 和 inputs2 的差
        diff = inputs1 - inputs2

        # 进行归一化
        normalized_diff = self.normalize(diff)
        return normalized_diff, targets

def custom_collate_fn(batch):
    # 过滤掉返回 None 的样本
    batch = [item for item in batch if item != (None, None)]

    # 如果所有样本都被过滤掉，返回空数据（或者你可以选择其他默认值）
    if len(batch) == 0:
        return None, None
    # 按照原来的方式合并有效数据
    normalized_diffs, targets = zip(*batch)
    normalized_diffs = torch.stack(normalized_diffs, 0)  # 堆叠归一化后的差
    targets = torch.stack(targets, 0)  # 堆叠目标
    return normalized_diffs, targets


import torch


def custom_collate_fn(batch):
    # 过滤掉返回 None 的样本
    batch = [item for item in batch if item != (None, None)]

    # 如果所有样本都被过滤掉，返回空数据（或者你可以选择其他默认值）
    if len(batch) == 0:
        return None, None
    # 按照原来的方式合并有效数据
    normalized_diffs, targets = zip(*batch)
    normalized_diffs = torch.stack(normalized_diffs, 0)  # 堆叠归一化后的差
    targets = torch.stack(targets, 0)  # 堆叠目标
    return normalized_diffs, targets
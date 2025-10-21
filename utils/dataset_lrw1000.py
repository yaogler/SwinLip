from torch.utils.data import Dataset
import cv2
import os
import glob
import numpy as np
import random
from .cvtransforms import *
import torch
from collections import defaultdict
from turbojpeg import TurboJPEG, TJPF_GRAY, TJSAMP_GRAY, TJFLAG_PROGRESSIVE


'''
jpeg = TurboJPEG(r'C:\libjpeg-turbo-gcc64\bin\libturbojpeg.dll')
class LRW1000_Dataset(Dataset):
    
    def __init__(self, phase, args):
        
        self.args = args
        self.data = []
        self.phase = phase
        if(self.phase == 'train'):
            self.index_root = 'LRW1000_Public_pkl_jpeg/trn'
        else:
            self.index_root = 'LRW1000_Public_pkl_jpeg/tst'                        
        
        self.data = glob.glob(os.path.join(self.index_root, '*.pkl'))
        

                                
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        pkl = torch.load(self.data[idx])
        video = pkl.get('video')
        video = [jpeg.decode(img, pixel_format=TJPF_GRAY) for img in video]        
        video = np.stack(video, 0)
        video = video[:,:,:,0]
        
        
        if(self.phase == 'train'):
            video = RandomCrop(video, (88, 88))
            video = HorizontalFlip(video)
        elif self.phase == 'val' or self.phase == 'test':
            video = CenterCrop(video, (88, 88))      
        
        pkl['video'] = torch.FloatTensor(video)[:,None,...] / 255.0        
                
        return pkl
'''

jpeg = TurboJPEG(r'C:\libjpeg-turbo-gcc64\bin\libturbojpeg.dll')


class LRW1000_Dataset(Dataset):

    def __init__(self, phase, args):

        self.args = args
        self.data = []
        self.phase = phase
        if (self.phase == 'train'):
            self.index_root = 'LRW1000_Public_pkl_jpeg_50/trn'  # 修改为50类别的目录
        else:
            self.index_root = 'LRW1000_Public_pkl_jpeg_50/tst'  # 修改为50类别的目录

        self.data = glob.glob(os.path.join(self.index_root, '*.pkl'))

        # 限制类别数量为50
        self.n_class = 50

        print(f"Loaded {len(self.data)} samples for {phase} from {self.index_root}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        pkl = torch.load(self.data[idx])
        video = pkl.get('video')
        video = [jpeg.decode(img, pixel_format=TJPF_GRAY) for img in video]
        video = np.stack(video, 0)
        video = video[:, :, :, 0]

        # 重新映射标签到0-49范围（确保是50个类别）
        original_label = pkl['label']
        # 如果原始标签大于等于50，我们需要重新映射
        # 但因为我们只处理了前50个类别，所以标签应该在0-49范围内
        if original_label >= self.n_class:
            # 如果出现意外情况，使用取模操作
            label = original_label % self.n_class
        else:
            label = original_label

        if (self.phase == 'train'):
            video = RandomCrop(video, (88, 88))
            video = HorizontalFlip(video)
        elif self.phase == 'val' or self.phase == 'test':
            video = CenterCrop(video, (88, 88))

        pkl['video'] = torch.FloatTensor(video)[:, None, ...] / 255.0
        pkl['label'] = label  # 更新标签

        return pkl
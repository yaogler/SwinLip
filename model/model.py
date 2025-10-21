from .video_cnn import VideoCNN
from .swin_lip import SwinLip
import torch
import torch.nn as nn
import random
from torch.cuda.amp import autocast, GradScaler

'''class VideoModel(nn.Module):

    def __init__(self, args, dropout=0.5):
        super(VideoModel, self).__init__()   
        
        self.args = args
        
        self.video_cnn = VideoCNN(se=self.args.se)        
        if(self.args.border):
            in_dim = 512 + 1
        else:
            in_dim = 512
        self.gru = nn.GRU(in_dim, 1024, 3, batch_first=True, bidirectional=True, dropout=0.2)        
            

        self.v_cls = nn.Linear(1024*2, self.args.n_class)     
        self.dropout = nn.Dropout(p=dropout)        

    def forward(self, v, border=None):
        self.gru.flatten_parameters()
        
        if(self.training):                            
            with autocast():
                f_v = self.video_cnn(v)  
                f_v = self.dropout(f_v)        
            f_v = f_v.float()
        else:                            
            f_v = self.video_cnn(v)  
            f_v = self.dropout(f_v)        
        
        if(self.args.border):
            border = border[:,:,None]
            h, _ = self.gru(torch.cat([f_v, border], -1))
        else:            
            h, _ = self.gru(f_v)
        
                                                                                                        
        y_v = self.v_cls(self.dropout(h)).mean(1)
            
        return y_v
'''

class VideoModel(nn.Module):
    def __init__(self, args, dropout=0.5):
        super(VideoModel, self).__init__()

        self.args = args

        # 根据参数选择视觉编码器
        if hasattr(args, 'visual_backbone') and args.visual_backbone == 'swinlip':
            # SwinLip 配置
            swin_config = {
                'img_size': 88,
                'patch_size': 11,
                'in_chans': 1,
                'embed_dim': 64,
                'depths': [2, 2, 6],
                'num_heads': [2, 4, 8],
                'window_sizes': [4, 4, 2],
                'temporal_dim': 512,
                'streaming': getattr(args, 'streaming', False),
                'drop_rate': 0.1,
                'attn_drop_rate': 0.1
            }
            self.video_cnn = SwinLip(**swin_config)
            # SwinLip 输出维度为 512
            visual_feat_dim = 512
        else:
            # 原始的 ResNet18
            self.video_cnn = VideoCNN(se=self.args.se)
            visual_feat_dim = 512

        # GRU 输入维度处理
        if self.args.border:
            in_dim = visual_feat_dim + 1  # 加上边界信息
        else:
            in_dim = visual_feat_dim

        self.gru = nn.GRU(in_dim, 1024, 3, batch_first=True, bidirectional=True, dropout=0.2)
        self.v_cls = nn.Linear(1024 * 2, self.args.n_class)
        self.dropout = nn.Dropout(p=dropout)

        # 记录使用的视觉编码器类型
        self.visual_backbone = getattr(args, 'visual_backbone', 'resnet18')

    def forward(self, v, border=None):
        self.gru.flatten_parameters()

        # 根据不同的视觉编码器处理输入
        if self.visual_backbone == 'swinlip':
            # SwinLip 需要 (B, C, T, H, W) 格式的输入
            # 原始输入 v 是 (B, T, C, H, W)，需要转换
            if v.dim() == 5 and v.size(2) == 1:  # (B, T, 1, H, W)
                v = v.permute(0, 2, 1, 3, 4)  # (B, 1, T, H, W)

        if self.training:
            with autocast():
                f_v = self.video_cnn(v)
                f_v = self.dropout(f_v)
            f_v = f_v.float()
        else:
            f_v = self.video_cnn(v)
            f_v = self.dropout(f_v)

            # 对于 SwinLip，输出已经是 (B, T, C) 格式，与 GRU 输入匹配
        # 对于原始 VideoCNN，需要确保输出格式一致

        if self.args.border:
            border = border[:, :, None]
            h, _ = self.gru(torch.cat([f_v, border], -1))
        else:
            h, _ = self.gru(f_v)

        y_v = self.v_cls(self.dropout(h)).mean(1)

        return y_v
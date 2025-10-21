import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import math
import os
import sys
import numpy as np
import time
from model import *
import torch.optim as optim 
import random
import pdb
import shutil
from LSR import LSR
from torch.cuda.amp import autocast, GradScaler
from utils.plot_utils import TrainingPlotter


torch.backends.cudnn.benchmark = True
parser = argparse.ArgumentParser()


def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Unsupported value encountered.')

parser.add_argument('--gpus', type=str, required=True)
parser.add_argument('--lr', type=float, required=True)
parser.add_argument('--batch_size', type=int, required=True)
parser.add_argument('--n_class', type=int, required=True)
parser.add_argument('--num_workers', type=int, required=True)
parser.add_argument('--max_epoch', type=int, required=True)
parser.add_argument('--test', type=str2bool, required=True)

parser.add_argument('--num_classes', type=int, default=-1,
                   help='number of classes to use for debugging (-1 means use all)')

# load opts
parser.add_argument('--weights', type=str, required=False, default=None)

# save prefix
parser.add_argument('--save_prefix', type=str, required=True)

# dataset
parser.add_argument('--dataset', type=str, required=True)
parser.add_argument('--border', type=str2bool, required=True)
parser.add_argument('--mixup', type=str2bool, required=True)
parser.add_argument('--label_smooth', type=str2bool, required=True)
parser.add_argument('--se', type=str2bool, required=True)

# SwinLip 特定参数
parser.add_argument('--visual_backbone', type=str, default='resnet18',
                   choices=['resnet18', 'swinlip'], help='visual backbone type')
parser.add_argument('--streaming', action='store_true',
                   help='use streaming mode for SwinLip (remove MHSA)')
parser.add_argument('--img_size', type=int, default=88,
                   help='input image size for SwinLip')
parser.add_argument('--patch_size', type=int, default=11,
                   help='patch size for SwinLip')
parser.add_argument('--temporal_dim', type=int, default=512,
                   help='temporal dimension for SwinLip output')


args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus

if(args.dataset == 'lrw'):
    from utils import LRWDataset as Dataset
elif(args.dataset == 'lrw1000'):
    from utils import LRW1000_Dataset as Dataset
    # 如果指定了 num_classes，则覆盖 n_class
    if args.num_classes > 0:
        args.n_class = args.num_classes
else:
    raise Exception('lrw or lrw1000')


video_model = VideoModel(args).cuda()

def parallel_model(model):
    model = nn.DataParallel(model)
    return model        


def load_missing(model, pretrained_dict):
    model_dict = model.state_dict()
    pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict.keys() and v.size() == model_dict[k].size()}                
    missed_params = [k for k, v in model_dict.items() if not k in pretrained_dict.keys()]
    
    print('loaded params/tot params:{}/{}'.format(len(pretrained_dict),len(model_dict)))
    print('miss matched params:',missed_params)
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    return model


# 学习率调整：SwinLip 使用不同的学习率策略
if args.visual_backbone == 'swinlip':
    # SwinLip 使用 AdamW 优化器，根据论文设置
    peak_lr = args.lr  # 3e-4
    initial_lr = 2e-7  # 从 2e-7 开始

    # 先设置优化器学习率为初始值
    optim_video = optim.AdamW(video_model.parameters(), lr=initial_lr, weight_decay=1e-2)

    # Cosine annealing with warmup
    if args.dataset == 'lrw1000':
        warmup_epochs = 6  # LRW-1000 使用 12 个 epoch 的 warmup
    else:
        warmup_epochs = 4  # LRW 使用 8 个 epoch 的 warmup

    # 计算总的训练步数
    dataset_train = Dataset('train', args)
    steps_per_epoch = len(dataset_train) // args.batch_size
    total_steps = steps_per_epoch * args.max_epoch
    warmup_steps = steps_per_epoch * warmup_epochs


    # 手动实现 warmup + cosine annealing
    def update_learning_rate(optimizer, current_step, warmup_steps, total_steps, initial_lr, peak_lr, min_lr=1e-6):
        if current_step < warmup_steps:
            # 线性 warmup
            lr = initial_lr + (peak_lr - initial_lr) * (current_step / warmup_steps)
        else:
            # Cosine annealing
            progress = (current_step - warmup_steps) / (total_steps - warmup_steps)
            lr = min_lr + 0.5 * (peak_lr - min_lr) * (1 + math.cos(math.pi * progress))

        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        return lr


    print(f"SwinLip training: initial_lr={initial_lr}, peak_lr={peak_lr}")
    print(f"Warmup: {warmup_epochs} epochs, {warmup_steps} steps")
    print(f"Total steps: {total_steps}")
else:
    # 原有的 ResNet 学习率策略
    lr = args.batch_size / 32.0 / torch.cuda.device_count() * args.lr
    optim_video = optim.Adam(video_model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optim_video, T_max=args.max_epoch, eta_min=5e-6)

if(args.weights is not None):
    print('load weights')
    weight = torch.load(args.weights, map_location=torch.device('cpu'))    
    if 'video_model' in weight:
        load_missing(video_model, weight.get('video_model'))
    else:
        # 如果权重文件没有 video_model 键，尝试直接加载
        load_missing(video_model, weight)
    
          
video_model = parallel_model(video_model)

def dataset2dataloader(dataset, batch_size, num_workers, shuffle=True):
    loader =  DataLoader(dataset,
            batch_size = batch_size, 
            num_workers = num_workers,   
            shuffle = shuffle,         
            drop_last = False,
            pin_memory=True)
    return loader

def add_msg(msg, k, v):
    if(msg != ''):
        msg = msg + ','
    msg = msg + k.format(v)
    return msg    

def test():
    
    with torch.no_grad():
        dataset = Dataset('val', args)
        print('Start Testing, Data Length:',len(dataset))
        loader = dataset2dataloader(dataset, args.batch_size, args.num_workers, shuffle=False)        
        
        print('start testing')
        v_acc = []
        entropy = []
        acc_mean = []
        total = 0
        cons_acc = 0.0
        cons_total = 0.0
        attns = []

        for (i_iter, input) in enumerate(loader):
            
            video_model.eval()
            
            tic = time.time()
            video = input.get('video').cuda(non_blocking=True)
            label = input.get('label').cuda(non_blocking=True)
            total = total + video.size(0)
            names = input.get('name')
            border = input.get('duration').cuda(non_blocking=True).float()

            # 对于 SwinLip，确保输入格式正确
            if args.visual_backbone == 'swinlip':
                # SwinLip 需要 (B, C, T, H, W) 格式
                if video.dim() == 5 and video.size(2) == 1:  # (B, T, 1, H, W)
                    video = video.permute(0, 2, 1, 3, 4)  # (B, 1, T, H, W)
            
            with autocast():
                if(args.border):
                    y_v = video_model(video, border)                                           
                else:
                    y_v = video_model(video)                                           
                                

            v_acc.extend((y_v.argmax(-1) == label).cpu().numpy().tolist())
            toc = time.time()
            if(i_iter % 10 == 0):  
                msg = ''              
                msg = add_msg(msg, 'v_acc={:.5f}', np.array(v_acc).reshape(-1).mean())                
                msg = add_msg(msg, 'eta={:.5f}', (toc-tic)*(len(loader)-i_iter)/3600.0)
                                
                print(msg)            

        acc = float(np.array(v_acc).reshape(-1).mean())
        msg = 'v_acc_{:.5f}_'.format(acc)
        
        return acc, msg                                 

def showLR(optimizer):
    lr = []
    for param_group in optimizer.param_groups:
        lr += ['{:.6f}'.format(param_group['lr'])]
    return ','.join(lr)

def train():            
    
    
    
    dataset = Dataset('train', args)
    print('Start Training, Data Length:',len(dataset))
    
    loader = dataset2dataloader(dataset, args.batch_size, args.num_workers)
        
    max_epoch = args.max_epoch    

    
    ce = nn.CrossEntropyLoss()

    tot_iter = 0
    best_acc = 0.0
    adjust_lr_count = 0
    alpha = 0.2
    beta_distribution = torch.distributions.beta.Beta(alpha, alpha)
    scaler = GradScaler()

    # 初始化绘图工具
    plot_save_dir = os.path.join(args.save_prefix, 'training_plots')
    plotter = TrainingPlotter(plot_save_dir)
    first_iteration_plotted = False

    for epoch in range(max_epoch):
        '''total = 0.0
        v_acc = 0.0
        total = 0.0   '''
        total_loss = 0.0
        total_accuracy = 0.0
        total_samples = 0
        
        lsr = LSR()
        
        
        for (i_iter, input) in enumerate(loader):
            tic = time.time()
            current_iter = tot_iter
            
            video_model.train()
            video = input.get('video').cuda(non_blocking=True)
            label = input.get('label').cuda(non_blocking=True).long()     
            border = input.get('duration').cuda(non_blocking=True).float()

            # 对于 SwinLip，调整输入格式
            if args.visual_backbone == 'swinlip':
                # SwinLip 需要 (B, C, T, H, W) 格式
                if video.dim() == 5 and video.size(2) == 1:  # (B, T, 1, H, W)
                    video = video.permute(0, 2, 1, 3, 4)  # (B, 1, T, H, W)
            
            loss = {}
            
            if(args.label_smooth):
                loss_fn = lsr
            else:
                loss_fn = nn.CrossEntropyLoss()
            
            with autocast():
                if(args.mixup):
                    lambda_ = np.random.beta(alpha, alpha)
                    index = torch.randperm(video.size(0)).cuda(non_blocking=True)
                    
                    mix_video = lambda_ * video + (1 - lambda_) * video[index, :]
                    mix_border = lambda_ * border + (1 - lambda_) * border[index, :]
                        
                    label_a, label_b = label, label[index]            

                    if(args.border):
                        y_v = video_model(mix_video, mix_border)       
                    else:                
                        y_v = video_model(mix_video)       

                    loss_bp = lambda_ * loss_fn(y_v, label_a) + (1 - lambda_) * loss_fn(y_v, label_b)
                    
                else:
                    if(args.border):
                        y_v = video_model(video, border)       
                    else:                
                        y_v = video_model(video)    
                        
                    loss_bp = loss_fn(y_v, label)

            # 计算准确率
            pred = y_v.argmax(dim=1)
            correct = (pred == label).float().sum()
            accuracy = correct / label.size(0)

            # 更新统计信息
            batch_size = video.size(0)
            total_loss += loss_bp.item() * batch_size
            total_accuracy += accuracy.item() * batch_size
            total_samples += batch_size

            loss['CE V'] = loss_bp
            loss['Acc'] = accuracy.item()
                
            optim_video.zero_grad()   
            scaler.scale(loss_bp).backward()  
            scaler.step(optim_video)
            scaler.update()

            # 对于 SwinLip，使用自定义的调度器
            if args.visual_backbone == 'swinlip':
                # 使用手动实现的学习率调度
                current_lr = update_learning_rate(
                    optim_video, tot_iter, warmup_steps, total_steps,
                    initial_lr, peak_lr
                )
            else:
                # 对于 ResNet，使用标准的调度器
                current_lr = optim_video.param_groups[0]['lr']

            plotter.update(tot_iter, loss_bp.item(), accuracy.item(), current_lr)
            if not first_iteration_plotted and tot_iter == 0:
                plotter.plot_first_iteration(tot_iter, loss_bp.item(), accuracy.item(), current_lr)
                first_iteration_plotted = True

            toc = time.time()
            
            msg = 'epoch={},train_iter={},eta={:.5f}'.format(epoch, tot_iter, (toc-tic)*(len(loader)-i_iter)/3600.0)
            for k, v in loss.items():                                                
                msg += ',{}={:.5f}'.format(k, v)
            msg = msg + str(',lr=' + str(showLR(optim_video)))                    
            msg = msg + str(',best_acc={:2f}'.format(best_acc))
            print(msg)                                
            
            if(i_iter == len(loader) - 1 or (epoch == 0 and i_iter == 0)):
                # 计算 epoch 平均指标
                avg_loss = total_loss / total_samples
                avg_acc = total_accuracy / total_samples
                print(f'Epoch {epoch} Summary: avg_loss={avg_loss:.4f}, avg_acc={avg_acc:.4f}')

                val_acc, msg = test()

                plotter.update(tot_iter, avg_loss, avg_acc, current_lr, val_loss=avg_loss, val_acc=val_acc)

                if(val_acc > best_acc):
                    savename = '{}_iter_{}_epoch_{}_{}.pt'.format(args.save_prefix, tot_iter, epoch, msg)
                    
                    temp = os.path.split(savename)[0]
                    if(not os.path.exists(temp)):
                        os.makedirs(temp)                    
                    torch.save(
                        {
                            'video_model': video_model.module.state_dict(),
                        }, savename)         
                     

                if(tot_iter != 0):
                    best_acc = max(val_acc, best_acc)

                plotter.plot_training_curves(current_epoch=epoch)
                plotter.save_training_data()
                    
            tot_iter += 1

        # 对于 ResNet，每个 epoch 更新学习率
        if args.visual_backbone == 'resnet18':
            scheduler.step()


if(__name__ == '__main__'):
    if(args.test):
        acc, msg = test()
        print(f'acc={acc}')
        exit()
    train()

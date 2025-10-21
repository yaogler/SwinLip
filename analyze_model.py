import torch
import argparse
import os
import sys
import json
import numpy as np
from torchsummary import summary
from fvcore.nn import FlopCountAnalysis, parameter_count

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from model import VideoModel


def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Unsupported value encountered.')


def count_parameters(model):
    """统计模型参数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        'total': total_params,
        'trainable': trainable_params,
        'total_M': total_params / 1e6,
        'trainable_M': trainable_params / 1e6
    }


def count_flops(model, input_shape, device='cuda'):
    """使用fvcore统计计算量(FLOPs)"""
    try:
        # 创建随机输入
        if len(input_shape) == 4:  # (C, T, H, W)
            dummy_input = torch.randn(1, *input_shape).to(device)
        elif len(input_shape) == 5:  # (B, C, T, H, W)
            dummy_input = torch.randn(*input_shape).to(device)
        else:
            raise ValueError(f"Unsupported input shape: {input_shape}")

        # 统计FLOPs
        flops = FlopCountAnalysis(model, dummy_input)
        total_flops = flops.total()

        return {
            'total': total_flops,
            'total_G': total_flops / 1e9
        }
    except Exception as e:
        print(f"Error in FLOPs calculation: {e}")
        return None


def analyze_visual_frontend(model, input_shape=(1, 40, 88, 88), device='cuda'):
    """分析视觉前端模型"""
    print("=" * 60)
    print("Visual Frontend Analysis")
    print("=" * 60)

    # 统计参数量
    params_info = count_parameters(model)
    print(f"Total Parameters: {params_info['total_M']:.2f} M")
    print(f"Trainable Parameters: {params_info['trainable_M']:.2f} M")

    # 统计FLOPs
    flops_info = count_flops(model, input_shape, device)
    if flops_info:
        print(f"FLOPs: {flops_info['total_G']:.2f} G")

    return params_info, flops_info


def analyze_joint_network(model, input_shape, device='cuda'):
    """分析视觉-后端联合网络"""
    print("=" * 60)
    print("Joint Network Analysis")
    print("=" * 60)

    # 统计参数量
    params_info = count_parameters(model)
    print(f"Total Parameters: {params_info['total_M']:.2f} M")
    print(f"Trainable Parameters: {params_info['trainable_M']:.2f} M")

    # 统计FLOPs
    flops_info = count_flops(model, input_shape, device)
    if flops_info:
        print(f"FLOPs: {flops_info['total_G']:.2f} G")

    return params_info, flops_info


def analyze_complete_model(video_model, args, device='cuda'):
    """完整模型分析"""
    print("\n" + "=" * 80)
    print("COMPLETE MODEL ANALYSIS")
    print("=" * 80)

    # 分析视觉前端
    if hasattr(video_model, 'module'):
        visual_frontend = video_model.module.video_cnn
    else:
        visual_frontend = video_model.video_cnn

    print("\n1. Visual Frontend Analysis:")

    # 根据不同的视觉前端设置不同的输入形状
    if args.visual_backbone == 'swinlip':
        # SwinLip 需要 (B, C, T, H, W) 格式
        visual_input_shape = (1, 1, 40, 88, 88)  # (B, C, T, H, W) for SwinLip
        joint_input_shape = (1, 1, 40, 88, 88)  # (B, C, T, H, W) for SwinLip
    else:
        # ResNet 需要 (B, T, C, H, W) 格式
        visual_input_shape = (1, 40, 1, 88, 88)  # (B, T, C, H, W) for ResNet
        joint_input_shape = (1, 40, 1, 88, 88)  # (B, T, C, H, W) for ResNet

    visual_params, visual_flops = analyze_visual_frontend(visual_frontend, visual_input_shape, device)

    # 分析联合网络（整个模型）
    print("\n2. Joint Network Analysis:")
    joint_params, joint_flops = analyze_joint_network(video_model, joint_input_shape, device)

    # 计算后端参数量和计算量（通过减法）
    backend_params = {
        'total': joint_params['total'] - visual_params['total'],
        'total_M': (joint_params['total'] - visual_params['total']) / 1e6
    }

    print("\n3. Backend Analysis (estimated):")
    print(f"Backend Parameters: {backend_params['total_M']:.2f} M")

    # 打印详细比较
    print("\n" + "=" * 60)
    print("Detailed Comparison")
    print("=" * 60)
    print(f"{'Component':<20} {'Params (M)':<15} {'FLOPs (G)':<15}")
    print(f"{'-' * 50}")
    visual_flops_str = f"{visual_flops['total_G']:.2f}" if visual_flops else 'N/A'
    backend_flops_str = 'N/A'  # 后端FLOPs我们没有单独计算
    joint_flops_str = f"{joint_flops['total_G']:.2f}" if joint_flops else 'N/A'
    print(f"{'Visual Frontend':<20} {visual_params['total_M']:<15.2f} {visual_flops_str:<15}")
    print(f"{'Backend':<20} {backend_params['total_M']:<15.2f} {backend_flops_str:<15}")
    print(f"{'Total':<20} {joint_params['total_M']:<15.2f} {joint_flops_str:<15}")

    # 保存分析结果
    analysis_results = {
        'visual_frontend': {
            'params_M': visual_params['total_M'],
            'flops_G': visual_flops['total_G'] if visual_flops else None
        },
        'backend': {
            'params_M': backend_params['total_M']
        },
        'joint_network': {
            'params_M': joint_params['total_M'],
            'flops_G': joint_flops['total_G'] if joint_flops else None
        },
        'args': vars(args)
    }

    return analysis_results


def main():
    parser = argparse.ArgumentParser(description='Model Analysis Tool')

    # 模型参数
    parser.add_argument('--gpus', type=str, default='0')
    parser.add_argument('--n_class', type=int, default=50)
    parser.add_argument('--visual_backbone', type=str, default='swinlip',
                        choices=['resnet18', 'swinlip'])
    parser.add_argument('--border', type=str2bool, default=True)
    parser.add_argument('--se', type=str2bool, default=False)
    parser.add_argument('--streaming', action='store_true')
    parser.add_argument('--save_results', type=str, default='model_analysis_results.json',
                        help='Path to save analysis results')

    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus

    # 创建模型
    print("Creating model...")
    video_model = VideoModel(args).cuda()

    # 分析模型
    analysis_results = analyze_complete_model(video_model, args)

    # 保存分析结果
    if args.save_results:
        with open(args.save_results, 'w') as f:
            # 将numpy类型转换为Python原生类型
            def convert_types(obj):
                if isinstance(obj, (np.integer, np.floating)):
                    return float(obj)
                elif isinstance(obj, dict):
                    return {k: convert_types(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_types(item) for item in obj]
                else:
                    return obj

            json.dump(convert_types(analysis_results), f, indent=2)
        print(f"\nAnalysis results saved to: {args.save_results}")

    # 打印SwinLip论文中的参考值
    print("\n" + "=" * 60)
    print("Reference Values from SwinLip Paper")
    print("=" * 60)
    print("SwinLip Visual Encoder:")
    print("  - Params: 12.46 M")
    print("  - FLOPs: 1.92 G")
    print("Complete Model (SwinLip + DC-TCN):")
    print("  - Params: 53.84 M")
    print("  - FLOPs: 3.40 G")

    # 与论文值比较
    print("\n" + "=" * 60)
    print("Comparison with Paper Values")
    print("=" * 60)

    our_visual_params = analysis_results['visual_frontend']['params_M']
    our_visual_flops = analysis_results['visual_frontend']['flops_G']
    our_joint_params = analysis_results['joint_network']['params_M']
    our_joint_flops = analysis_results['joint_network']['flops_G']

    if our_visual_params and our_visual_flops:
        print(f"Visual Encoder Params: {our_visual_params:.2f} M (Paper: 12.46 M)")
        print(f"Visual Encoder FLOPs: {our_visual_flops:.2f} G (Paper: 1.92 G)")

    if our_joint_params and our_joint_flops:
        print(f"Joint Network Params: {our_joint_params:.2f} M (Paper: 53.84 M)")
        print(f"Joint Network FLOPs: {our_joint_flops:.2f} G (Paper: 3.40 G)")


if __name__ == '__main__':
    main()
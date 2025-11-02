import os
import sys
import argparse
import torch

# 添加项目路径
sys.path.insert(1, os.path.join(sys.path[0], './utils'))
sys.path.insert(1, os.path.join(sys.path[0], './pytorch'))

from utilities import create_folder, get_filename
from models import *
from pytorch_utils import move_data_to_device
import config

def audio_tagging(audio_path, checkpoint_path, model_type="Cnn14", use_cuda=True):
    """推理音频文件的标签"""
    # 参数设置
    sample_rate = 32000
    window_size = 1024
    hop_size = 320
    mel_bins = 64
    fmin = 50
    fmax = 14000
    
    # 检查模型文件是否存在
    if not os.path.exists(checkpoint_path):
        print(f"错误: 模型文件 '{checkpoint_path}' 不存在")
        print("请手动从以下链接下载模型文件:")
        print("https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1")
        return None
    
    # 检查音频文件是否存在
    if not os.path.exists(audio_path):
        print(f"错误: 音频文件 '{audio_path}' 不存在")
        return None
    
    # 设置设备
    device = torch.device('cuda') if use_cuda and torch.cuda.is_available() else torch.device('cpu')
    print(f"使用设备: {device}")
    
    classes_num = config.classes_num
    labels = config.labels

    # 创建模型
    print(f"加载模型: {model_type}")
    Model = eval(model_type)
    model = Model(sample_rate=sample_rate, window_size=window_size, 
        hop_size=hop_size, mel_bins=mel_bins, fmin=fmin, fmax=fmax, 
        classes_num=classes_num)
    
    # 加载模型权重
    print(f"加载模型权重: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model'])
    except Exception as e:
        print(f"加载模型权重时出错: {e}")
        return None

    # 并行处理
    if 'cuda' in str(device):
        model.to(device)
        print('GPU数量: {}'.format(torch.cuda.device_count()))
        model = torch.nn.DataParallel(model)
    else:
        print('使用CPU进行推理')
    
    # 加载音频
    print(f"加载音频文件: {audio_path}")
    try:
        import librosa
        (waveform, _) = librosa.core.load(audio_path, sr=sample_rate, mono=True)
        waveform = waveform[None, :]    # (1, audio_length)
        waveform = move_data_to_device(waveform, device)
    except Exception as e:
        print(f"加载音频文件时出错: {e}")
        return None

    # 进行推理
    print("开始推理...")
    with torch.no_grad():
        model.eval()
        batch_output_dict = model(waveform, None)

    clipwise_output = batch_output_dict['clipwise_output'].data.cpu().numpy()[0]
    sorted_indexes = np.argsort(clipwise_output)[::-1]

    # 打印音频标签结果（前10个）
    print("\n音频标签结果（概率从高到低）:")
    for k in range(10):
        print('{}: {:.3f}'.format(np.array(labels)[sorted_indexes[k]], 
            clipwise_output[sorted_indexes[k]]))

    # 打印嵌入向量信息
    if 'embedding' in batch_output_dict.keys():
        embedding = batch_output_dict['embedding'].data.cpu().numpy()[0]
        print('\n嵌入向量形状: {}'.format(embedding.shape))

    return clipwise_output, labels

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='音频标签推理脚本')
    parser.add_argument('--audio_path', type=str, default='1-22694-B.ogg', 
                        help='要推理的音频文件路径')
    parser.add_argument('--checkpoint_path', type=str, default='Cnn14_mAP=0.431.pth', 
                        help='模型权重文件路径')
    parser.add_argument('--model_type', type=str, default='Cnn14', 
                        help='模型类型')
    parser.add_argument('--no_cuda', action='store_true', default=False, 
                        help='不使用CUDA进行推理')
    
    args = parser.parse_args()
    
    # 导入numpy（在脚本中需要）
    import numpy as np
    
    # 运行推理
    audio_tagging(
        audio_path=args.audio_path,
        checkpoint_path=args.checkpoint_path,
        model_type=args.model_type,
        use_cuda=not args.no_cuda
    )
    
    print("\n推理脚本执行完成。")
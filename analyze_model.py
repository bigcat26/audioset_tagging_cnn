import torch
import os
import sys

# 添加项目根目录到Python路径
sys.path.append('.')

# 导入模型
from pytorch.models import Cnn14
from torchlibrosa.stft import Spectrogram, LogmelFilterBank

# 设置模型参数
SAMPLE_RATE = 32000
WINDOW_SIZE = 1024
HOP_SIZE = 320
MEL_BINS = 64
FMIN = 50
FMAX = 14000
CLASSES_NUM = 527  # 从class_labels_indices.csv可以看到有527个类别

def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def print_model_info(model):
    """打印模型信息"""
    print("=== 模型结构 ===")
    print(model)
    print(f"\n=== 总参数量 ===")
    total_params = count_parameters(model)
    print(f"总参数量: {total_params:,}")
    print(f"总参数量 (MB): {total_params * 4 / 1024 / 1024:.2f} MB")

def analyze_input_output(model):
    """分析模型输入输出结构"""
    # 创建一个示例输入
    # 假设音频长度为10秒，采样率32000Hz
    audio_length = 10
    batch_size = 1
    sample_input = torch.randn(batch_size, SAMPLE_RATE * audio_length)
    
    print(f"\n=== 输入结构 ===")
    print(f"输入tensor数量: 1")
    print(f"输入tensor shape: {sample_input.shape}")
    print(f"输入数据类型: torch.Tensor (浮点音频波形数据)")
    
    # 进行前向传播
    model.eval()
    with torch.no_grad():
        output = model(sample_input)
    
    print(f"\n=== 输出结构 ===")
    print(f"输出类型: 字典")
    print(f"输出键值: {list(output.keys())}")
    
    for key, value in output.items():
        print(f"\n- {key}:")
        print(f"  shape: {value.shape}")
        print(f"  数据类型: {value.dtype}")
        if key == 'clipwise_output':
            print(f"  说明: 每个类别的预测概率")
        elif key == 'embedding':
            print(f"  说明: 音频特征嵌入向量")

def analyze_labels():
    """分析标签信息"""
    labels_file = 'metadata/class_labels_indices.csv'
    if os.path.exists(labels_file):
        with open(labels_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        # 第一行是标题，剩下的是标签
        labels_count = len(lines) - 1
        print(f"\n=== 标签信息 ===")
        print(f"标签文件: {labels_file}")
        print(f"标签总数: {labels_count}")
        print(f"前5个标签:")
        for line in lines[1:6]:
            parts = line.strip().split(',')
            if len(parts) >= 3:
                print(f"  {parts[0]}: {parts[2]}")

if __name__ == "__main__":
    print("正在分析Cnn14模型...")
    
    # 创建模型实例
    model = Cnn14(
        sample_rate=SAMPLE_RATE,
        window_size=WINDOW_SIZE,
        hop_size=HOP_SIZE,
        mel_bins=MEL_BINS,
        fmin=FMIN,
        fmax=FMAX,
        classes_num=CLASSES_NUM
    )
    
    # 打印模型backbone结构
    print("\n=== Backbone结构分析 ===")
    print("Cnn14的Backbone是一个6层卷积神经网络，主要包含:")
    print("1. 特征提取层: Spectrogram + LogmelFilterBank (提取音频特征)")
    print("2. 6个ConvBlock堆叠，每个ConvBlock包含:")
    print("   - 两个3x3卷积层")
    print("   - 批归一化层")
    print("   - ReLU激活函数")
    print("   - 池化层 (大部分是2x2平均池化)")
    print("3. 分类头: 全连接层 + Sigmoid激活")
    
    # 打印模型参数量
    print_model_info(model)
    
    # 分析输入输出结构
    analyze_input_output(model)
    
    # 分析标签信息
    analyze_labels()
    
    print("\n模型分析完成!")
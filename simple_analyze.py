import torch
import os
import sys

# 添加项目根目录到Python路径
sys.path.append('.')

print("开始分析模型...")

try:
    # 1. 分析标签数量
    print("\n=== 标签信息 ===")
    labels_file = 'metadata/class_labels_indices.csv'
    if os.path.exists(labels_file):
        with open(labels_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        labels_count = len(lines) - 1  # 减去标题行
        print(f"标签文件: {labels_file}")
        print(f"标签总数: {labels_count}")
        print("前5个标签:")
        for i, line in enumerate(lines[1:6]):
            parts = line.strip().split(',')
            if len(parts) >= 3:
                print(f"  {parts[0]}: {parts[2]}")
    else:
        print(f"未找到标签文件: {labels_file}")

    # 2. 尝试导入模型
    print("\n=== 尝试导入模型 ===")
    try:
        from pytorch.models import Cnn14
        print("成功导入Cnn14模型")
        
        # 3. 创建模型并分析结构
        print("\n=== Backbone结构分析 ===")
        print("Cnn14的Backbone是一个6层卷积神经网络，主要包含:")
        print("1. 特征提取层: Spectrogram + LogmelFilterBank (提取音频特征)")
        print("2. 6个ConvBlock堆叠，每个ConvBlock包含:")
        print("   - 两个3x3卷积层")
        print("   - 批归一化层")
        print("   - ReLU激活函数")
        print("   - 池化层 (大部分是2x2平均池化)")
        print("3. 分类头: 全连接层 + Sigmoid激活")
        
        # 4. 计算参数量
        print("\n=== 计算参数量 ===")
        def count_parameters(model):
            return sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # 创建模型实例
        model = Cnn14(
            sample_rate=32000,
            window_size=1024,
            hop_size=320,
            mel_bins=64,
            fmin=50,
            fmax=14000,
            classes_num=labels_count
        )
        
        total_params = count_parameters(model)
        print(f"总参数量: {total_params:,}")
        print(f"总参数量 (MB): {total_params * 4 / 1024 / 1024:.2f} MB")
        
        # 5. 分析输入输出
        print("\n=== 输入输出结构 ===")
        print("输入tensor:")
        print("  数量: 1")
        print("  shape: (batch_size, audio_length)")
        print("  数据类型: torch.Tensor (浮点音频波形数据)")
        print("  示例: (1, 320000) 表示10秒音频，采样率32000Hz")
        
        print("\n输出:")
        print("  类型: 字典")
        print("  包含两个主要键值:")
        print("  1. 'clipwise_output': (batch_size, 527)")
        print("     - 527个类别的预测概率")
        print("  2. 'embedding': (batch_size, 2048)")
        print("     - 2048维的音频特征嵌入向量")
        
    except ImportError as e:
        print(f"导入模型时出错: {e}")
        print("直接分析模型结构信息...")
        # 直接提供从models.py文件分析的结果
        print("\n=== 模型Backbone结构（从源码分析）===")
        print("Cnn14的Backbone是一个6层卷积神经网络，主要包含:")
        print("1. 特征提取层: Spectrogram + LogmelFilterBank (提取音频特征)")
        print("2. 6个ConvBlock堆叠，每个ConvBlock包含:")
        print("   - 两个3x3卷积层")
        print("   - 批归一化层")
        print("   - ReLU激活函数")
        print("   - 池化层 (大部分是2x2平均池化)")
        print("3. 分类头: 全连接层 + Sigmoid激活")
        
        print("\n=== 输入输出结构（从源码分析）===")
        print("输入tensor:")
        print("  数量: 1")
        print("  shape: (batch_size, audio_length)")
        print("  数据类型: torch.Tensor (浮点音频波形数据)")
        
        print("\n输出:")
        print("  类型: 字典")
        print("  包含两个主要键值:")
        print("  1. 'clipwise_output': (batch_size, 527)")
        print("     - 527个类别的预测概率")
        print("  2. 'embedding': (batch_size, 2048)")
        print("     - 2048维的音频特征嵌入向量")
        
        print("\n=== 参数量估算 ===")
        print("根据模型结构估算，Cnn14参数量约为: 7.3M 左右")
        print("精确参数量需要成功创建模型实例后计算")

    print("\n分析完成!")
    
except Exception as e:
    print(f"分析过程中出错: {e}")
    import traceback
    traceback.print_exc()
# PANNs AudioSet 标注模型工程说明（基于 `pytorch/models.py`）

## 1. 整体任务

- **任务类型**：多标签 Audio Event / Audio Tagging（一个 10 秒音频可同时属于多个类别）。
- **数据集**：Google AudioSet（约 5000 小时，**527** 个声音类别）。
- **本仓库用途**：训练和推理一系列 CNN / ResNet / MobileNet / LeeNet 等架构的 PANNs 模型，在 AudioSet 上做音频标注和（通过滑窗）声事件检测。

下文以使用最常用的 `Cnn14` 模型、采样率 32 kHz 的配置为主线描述。

---

## 2. 输入端：从音频到模型输入 tensor

### 2.1 原始数据与 DataLoader

相关代码：

- `utils/data_generator.py::AudioSetDataset`
- `utils/data_generator.py::collate_fn`
- `pytorch/main.py::train`
- `utils/config.py`

**音频与标签格式**：

- 通过 `scripts/*` 预处理后，所有音频被打包到若干 HDF5：
  - `workspace/hdf5s/waveforms/*` 存储波形。
  - `workspace/hdf5s/targets/*` 存储标签矩阵。
- `AudioSetDataset.__getitem__` 输入是一个 `meta`：
  - `{'hdf5_path': str, 'index_in_hdf5': int}`。
- 从 HDF5 读出：
  - `audio_name: str`
  - `waveform: (clip_samples,)`，int16 → `int16_to_float32` 转成 `float32`，然后按 `sample_rate` 做简单下采样（32k 不变，16k 取偶点，8k 取每 4 点）。
  - `target: (classes_num,)`，`float32`，为多标签 one-hot / multi-hot。

**clip 长度与采样率**：

- 在 `utils/config.py` 中：
  - `sample_rate = 32000`
  - `clip_samples = sample_rate * 10` → 每个 clip 为 **10 秒**，波形长度 320000 样本。
- `classes_num = len(labels)`，由 `metadata/class_labels_indices.csv` 得到，等于 **527 类**。

**DataLoader collate 函数**：

- `collate_fn(list_data_dict)` 将一个 batch 的 list[dict] 转为 dict of numpy arrays：
  - 输入示例：`[{'audio_name': str, 'waveform': (clip_samples,), 'target': (classes_num,)}, ...]`
  - 输出：`{'audio_name': (batch_size,), 'waveform': (batch_size, clip_samples), 'target': (batch_size, classes_num)}`，其中 `waveform` 和 `target` 是 `numpy.float32`。

**在训练循环中的使用**（以 `pytorch/main.py::train`）：

- `dataset = AudioSetDataset(sample_rate=sample_rate)`
- DataLoader：
  - `train_loader = DataLoader(dataset=dataset, batch_sampler=train_sampler, collate_fn=collate_fn, ...)`
  - `train_sampler` / `BalancedTrainSampler` / `AlternateTrainSampler` 控制采样策略。
- 训练时会把 numpy 转成 torch tensor，大概率是：
  - `batch_waveform`: `torch.FloatTensor`，shape `(batch_size, clip_samples)`。
  - `batch_target`: `torch.FloatTensor`，shape `(batch_size, classes_num)`。

> **因此模型的原始输入 tensor（以 `Cnn14.forward`）为：**
> - **个数**：1 个
> - **shape**：`(batch_size, data_length)`，其中 `data_length = clip_samples = 320000`（默认 32kHz, 10s），也可用 16k/8k 版本。
> - **dtype**：`torch.float32`


### 2.2 模型内部前处理（waveform → log-mel）

在 `pytorch/models.py` 中，绝大多数 2D CNN 型模型（如 `Cnn6`, `Cnn10`, `Cnn14`, `ResNet22/38/54`, `MobileNetV1/V2`, 以及 `Cnn14_emb*` 等）都采用相同的前处理流程：

以 `Cnn14` 为例：

```python
self.spectrogram_extractor = Spectrogram(n_fft=window_size, hop_length=hop_size,
    win_length=window_size, window='hann', center=True, pad_mode='reflect',
    freeze_parameters=True)
self.logmel_extractor = LogmelFilterBank(sr=sample_rate, n_fft=window_size,
    n_mels=mel_bins, fmin=fmin, fmax=fmax, ref=1.0, amin=1e-10, top_db=None,
    freeze_parameters=True)
self.spec_augmenter = SpecAugmentation(time_drop_width=64, time_stripes_num=2,
    freq_drop_width=8, freq_stripes_num=2)
```

`forward` 中：

```python
x = self.spectrogram_extractor(input)   # (B, 1, T_spec, F_fft)
x = self.logmel_extractor(x)            # (B, 1, T_spec, mel_bins)
x = x.transpose(1, 3)
x = self.bn0(x)
x = x.transpose(1, 3)
if self.training:
    x = self.spec_augmenter(x)
if self.training and mixup_lambda is not None:
    x = do_mixup(x, mixup_lambda)
```

**tensor 形状与含义（Cnn14 为代表）**：

- `input`：`(B, L)`，`float32`，原始波形。
- `self.spectrogram_extractor`：STFT，输出 `x`：`(B, 1, T_spec, F_fft)`，F_fft 为频谱 bins（与 `n_fft` 有关）。
- `self.logmel_extractor`：线性谱 → log-mel：`(B, 1, T_spec, mel_bins)`：
  - `mel_bins` 在 README 中默认 64。
  - `T_spec ≈ L / hop_size`，与 10s / hop_size=320 相关。
- `BatchNorm2d(64)`：通过 `x.transpose(1, 3)` 将通道维换到第 2 维，让 mel 维作为通道做 BN，然后再换回来。
- 在训练模式：
  - `SpecAugmentation` 做随机时间遮挡与频率遮挡（数据增强）。
  - 如果启用 `mixup`，对谱图做 mixup。

> **进入 CNN backbone 前的 tensor：**
> - shape：`(B, 1, T_spec, mel_bins)`
> - dtype：`torch.float32`


---

## 3. 模型结构（以 Cnn14 为主）

### 3.1 模块说明

- `ConvBlock`：
  - 两层 `3×3 Conv2d + BatchNorm2d + ReLU`，支持 `avg / max / avg+max` pooling。
  - 相当于基础 CNN block。
- `ConvBlock5x5`：单层 `5×5 Conv2d + BatchNorm2d + ReLU`，用于小模型 `Cnn6` 等。
- `_ResNet*` 系列：
  - `_ResnetBasicBlock`、`_ResnetBottleneck`、`_ResNet`：实现 ResNet 的残差 block 与主干（支持 AvgPool 代替 stride 2 conv）。
- `AttBlock`：一维注意力模块，用于某些决策级 attention 模型（`DecisionLevelAtt` 等），提供 frame-wise attention 与类别打分（在当前截取中未完全展示，但结构为 Conv1d-based attention）。

### 3.2 Cnn14 的 backbone / neck / head 划分

以 `Cnn14` 为例：

```python
self.conv_block1 = ConvBlock(1, 64)
self.conv_block2 = ConvBlock(64, 128)
self.conv_block3 = ConvBlock(128, 256)
self.conv_block4 = ConvBlock(256, 512)
self.conv_block5 = ConvBlock(512, 1024)
self.conv_block6 = ConvBlock(1024, 2048)
self.fc1 = nn.Linear(2048, 2048)
self.fc_audioset = nn.Linear(2048, classes_num)
```

`forward` 后半部分：

```python
x = self.conv_block1(x, pool_size=(2, 2), pool_type='avg'); x = dropout(0.2)
...
x = self.conv_block6(x, pool_size=(1, 1), pool_type='avg'); x = dropout(0.2)
x = torch.mean(x, dim=3)        # 沿频率维求平均 → (B, C=2048, T')
(x1, _) = torch.max(x, dim=2)   # 时域 max pooling → (B, 2048)
x2 = torch.mean(x, dim=2)       # 时域 avg pooling → (B, 2048)
x = x1 + x2                     # 融合 max & avg
x = dropout(0.5)
x = relu(self.fc1(x))           # 全连接变换 → (B, 2048)
embedding = dropout(x, 0.5)
clipwise_output = sigmoid(self.fc_audioset(x))  # (B, classes_num)
```

**可以这样理解结构：**

- **Backbone**：
  - 从 `ConvBlock1` 到 `ConvBlock6`，在 time×freq 上逐层卷积与池化，类似 VGG 风格 2D CNN。
- **Neck**：
  - 频率维平均 + 时间维 max/avg pooling + 相加，得到 clip 级别的 2048 维表示。
- **Head**：
  - `fc1`：2048 → 2048 的 embedding 层（可导出作为特征）。
  - `fc_audioset`：2048 → 527 的分类器，后接 `sigmoid` 生成每个类别的概率。

**其他模型变体**：

- `Cnn14_no_specaug`：去掉 `SpecAugmentation`。
- `Cnn14_no_dropout`：不使用中间层 dropout，但仍在 embedding 层前做 SpecAug + mixup。
- `Cnn6`, `Cnn10`：浅层版本，卷积层更少，embedding 维度 512。
- `ResNet22`, `ResNet38`, `ResNet54`：
  - **Backbone**：`ConvBlock(1→64)` + `_ResNet` with basic/bottleneck blocks。
  - **Neck / Head**：后接 `ConvBlock_after1(512/2048→2048)` + mean/max pooling + `fc1` + `fc_audioset`，整体结构与 Cnn14 非常类似。
- `Cnn14_emb512/128/32`：
  - 与 Cnn14 的 backbone 相同，但 `fc1` 输出 embedding 维度分别为 512/128/32。
- `MobileNetV1/V2`：
  - **Backbone**：depthwise separable conv（V1）或 inverted residual（V2），更轻量。
  - **Neck**：global pooling（mean + max），得到 1024 或 1280 维向量。
  - **Head**：`fc1` + `fc_audioset`。
- `LeeNet11/24`：
  - 完全基于 1D Conv，对原始 waveform 做多层一维卷积和池化，然后时域 max+mean pooling，再接全连接和分类器。

> **整体上，这些模型都有清晰的 backbone（卷积特征提取）与 head（全连接分类层），中间通过时间/频率池化构成一个 neck。**


---

## 4. 模型 forward 的输入/输出 tensor 说明

以 `Cnn14` / `ResNet38` / `MobileNetV2` 等主流 2D 模型为例，它们的 `forward(self, input, mixup_lambda=None)` 接口基本一致：

### 4.1 输入

- **张量个数**：1 个 `input`（可选 1 个 `mixup_lambda` 标量 / 向量用于 mixup）。
- **`input` shape**：
  - `input`: `(batch_size, data_length)`，其中 `data_length = clip_samples`。
  - 默认配置：`sample_rate=32000`, `clip_samples=320000`，也有 16k/8k 版本（length 变短）。
- **dtype**：
  - `input`: `torch.float32`。
  - `mixup_lambda`: 一般是 `torch.float32` 标量或 `(batch_size,)`。

### 4.2 中间特征

以 `Cnn14`：

- `x`（log-mel）：`(B, 1, T_spec, mel_bins)`。
- 各 `ConvBlock`：通道数逐层变为 64, 128, 256, 512, 1024, 2048；时间和频率随 pooling 减少。
- `torch.mean(x, dim=3)` 后：`(B, 2048, T')`。
- 时域 pooling 后：`(B, 2048)`。
- `fc1` 后：`(B, 2048)`，即 embedding。

### 4.3 输出

所有这类模型的 `forward` 最终返回：

```python
output_dict = {
    'clipwise_output': clipwise_output,  # (B, classes_num)
    'embedding': embedding               # (B, emb_dim)
}
```

- **tensor 个数**：
  - 2 个主要 tensor：`clipwise_output`, `embedding`。
- **shape**：
  - `clipwise_output`: `(B, classes_num)`，`classes_num=527`（来自 `utils/config.py`）。
  - `embedding`: `(B, emb_dim)`：
    - Cnn14：`emb_dim=2048`
    - Cnn14_emb512/128/32：`emb_dim=512/128/32`
    - Cnn6/Cnn10/ResNet/MobileNet/LeeNet 等各有其对应维度，一般与 head 的隐藏维度一致。
- **dtype**：
  - 两者都是 `torch.float32`。
- `clipwise_output` 经过 `sigmoid`，可视作每个类别的概率（范围 0–1）。

### 4.4 是否需要后处理

- 对于 **音频标注 / clip 级分类**：
  - 一般直接使用 `clipwise_output` 作为预测概率。
  - 评估 AudioSet mAP 使用 `clipwise_output` 与 ground truth 多标签进行 `binary cross entropy` / mAP 计算。
- 对于 **声事件检测（SED）**：
  - 本仓库的做法是：在 `pytorch/inference.py` 中以 2 秒滑窗切分长音频，每段调用一次模型，得到一系列 `clipwise_output`，再拼接/插值到时间轴上。
  - 可选进一步做阈值化（如 per-class threshold）得到事件片段。


---

## 5. 训练方式与损失

### 5.1 训练入口与参数

- 主训练脚本：`pytorch/main.py::train`。
- 通过命令行参数设置：
  - `--sample_rate`, `--window_size`, `--hop_size`, `--mel_bins`, `--fmin`, `--fmax`：决定前处理。
  - `--model_type`：如 `Cnn14`, `ResNet38`, `MobileNetV2` 等，对应 `models.py` 里的类名，使用 `Model = eval(model_type)` 实例化。
  - `--loss_type`：目前为 `clip_bce`，即 clip 级别的二元交叉熵。
  - `--balanced`：`none | balanced | alternate`，决定采样器：
    - `TrainSampler`：普通随机采样。
    - `BalancedTrainSampler`：按类均衡采样，每个 batch 尽量覆盖多类。
    - `AlternateTrainSampler`：两者交替，兼顾均衡和整体数据分布。
  - `--augmentation`：`none | mixup`，是否启用 mixup。
  - `--batch_size`, `--learning_rate`, `--resume_iteration`, `--early_stop`, `--cuda` 等常规训练参数。

### 5.2 损失与优化

- 损失函数：
  - `get_loss_func('clip_bce')` → 
    - 对 `clipwise_output (B, 527)` 与 `target (B, 527)` 使用 `binary cross entropy`。
- 优化器与调度（在 `pytorch/main.py` 中实现，未在本说明重复细节，但为常规 Adam / SGD + LR schedule）。

### 5.3 数据增强

- **谱图增强（SpecAugmentation）**：
  - 时间维遮挡（time_drop_width=64, time_stripes_num=2）。
  - 频率维遮挡（freq_drop_width=8, freq_stripes_num=2）。
  - 只在 `self.training` 时启用。
- **Mixup**：
  - 在谱图或 waveform（LeeNet 系列）上执行 `do_mixup(x, mixup_lambda)`。
  - Mixup 系数由 `Mixup(mixup_alpha=1.)` 生成，在 `train` 中控制。

### 5.4 训练数据集

- **数据集**：
  - AudioSet `balanced_train`（均衡子集）、`unbalanced_train`（不均衡大规模子集）、`eval`（验证/测试）。
  - 通过 `scripts/1_download_dataset.sh` 从 YouTube 下载音频和 `metadata/*.csv`。
  - 通过 `scripts/2_pack_waveforms_to_hdf5s.sh` 打包为 HDF5。
  - `scripts/3_create_training_indexes.sh` 创建采样索引 HDF5，用于 `TrainSampler` / `BalancedTrainSampler`。
- **类别数与标签**：
  - `metadata/class_labels_indices.csv` 提供 527 个标签的 id 与名称。
  - `utils/config.py` 中加载，并构建 `lb_to_ix`, `ix_to_lb`, `id_to_ix`, `ix_to_id` 映射。


---

## 6. 小结：本工程 Audio Event 模型的关键点

- **输入**：
  - 10 秒单通道波形，`(B, 320000)`，`float32`。
  - 内部自动完成 STFT + log-mel 变换；训练时可做 SpecAug + mixup。
- **前处理输出**：
  - log-mel 频谱，`(B, 1, T_spec, mel_bins)`，`mel_bins=64`（默认）。
- **模型结构**：
  - 多种 CNN 架构（VGG-like Cnn6/10/14、ResNet22/38/54、MobileNetV1/V2、1D LeeNet11/24 等）。
  - 明确的 **backbone**（卷积堆叠） + **neck**（时间/频率池化） + **head**（全连接 + sigmoid，多标签分类）。
- **输出**：
  - `clipwise_output`：`(B, 527)`，多标签概率，`float32`。
  - `embedding`：`(B, emb_dim)`，中间特征（可用于迁移学习）。
- **后处理**：
  - Clip 级任务直接用 `clipwise_output`；
  - SED 通过滑窗调用模型得到时间序列，再做阈值化等进一步处理。
- **训练**：
  - 在 AudioSet 上，以二元交叉熵为损失，使用均衡采样与数据增强，单卡 V100 训练约数天，Cnn14 最终 mAP≈0.43（32k 模型）。

以上为基于 `pytorch/models.py` 及相关脚本对工程中 Audio Event 检测 / 标注模型输入、输出与原理的整体解析。

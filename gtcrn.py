"""
GTCRN: ShuffleNetV2 + SFE + TRA + 2 DPGRNN
Ultra tiny, 33.0 MMACs, 23.67 K params
"""
import torch
import numpy as np
import torch.nn as nn
from einops import rearrange

'''
1、频带变换：将高频部分的线性频率子带转换为ERB尺度的子带
2、频带压缩：减少高频部分的频带数量，降低模型计算量
3、听觉特性模拟：模拟人耳对不同频率的敏感度
'''
# 等效矩阵带宽滤波器组模块，处理音频信号的频带转换
# 基于听觉感知的频带转换模块，将传统的线性频率尺度转换为符合人耳听觉特性的ERB尺度。
class ERB(nn.Module):
    # 初始化函数
    """
    erb_subband_1：低频部分保持的线性子带数量
    erb_subband_2：高频部分转换后的ERB子带数量
    nfft=512：FFT大小,快速傅里叶变换单次计算中使用的数据点数量，为2的整数幂，块越大，分辨率越高，但需要更多算力和计算时间
    high_lim=8000：处理的最高频率（Hz）
    fs=16000：采样率（Hz）为处理的最高频率乘2，奈奎斯特定理
    """
    def __init__(self, erb_subband_1, erb_subband_2, nfft=512, high_lim=8000, fs=16000):
        super().__init__()
        erb_filters = self.erb_filter_banks(erb_subband_1, erb_subband_2, nfft, high_lim, fs)
        nfreqs = nfft//2 + 1
        self.erb_subband_1 = erb_subband_1
        self.erb_fc = nn.Linear(nfreqs-erb_subband_1, erb_subband_2, bias=False)
        self.ierb_fc = nn.Linear(erb_subband_2, nfreqs-erb_subband_1, bias=False)
        self.erb_fc.weight = nn.Parameter(erb_filters, requires_grad=False)
        self.ierb_fc.weight = nn.Parameter(erb_filters.T, requires_grad=False)

    # Hz频率-->ERB尺度
    def hz2erb(self, freq_hz):
        erb_f = 21.4*np.log10(0.00437*freq_hz + 1)
        return erb_f
    # ERB尺度-->Hz频率
    def erb2hz(self, erb_f):
        freq_hz = (10**(erb_f/21.4) - 1)/0.00437
        return freq_hz

    # ERB滤波器组生成
    """
    计算低频界限：low_lim = erb_subband_1/nfft * fs
    将频率界限转换为ERB尺度
    在ERB尺度上均匀划分频带
    创建三角滤波器组（类似于梅尔滤波器组）
    """
    def erb_filter_banks(self, erb_subband_1, erb_subband_2, nfft=512, high_lim=8000, fs=16000):
        low_lim = erb_subband_1/nfft * fs  #低频界限(hz)
        # ERB界限
        erb_low = self.hz2erb(low_lim)
        erb_high = self.hz2erb(high_lim)
        erb_points = np.linspace(erb_low, erb_high, erb_subband_2)
        bins = np.round(self.erb2hz(erb_points)/fs*nfft).astype(np.int32)
        erb_filters = np.zeros([erb_subband_2, nfft // 2 + 1], dtype=np.float32)

        erb_filters[0, bins[0]:bins[1]] = (bins[1] - np.arange(bins[0], bins[1]) + 1e-12) \
                                          / (bins[1] - bins[0] + 1e-12)
        for i in range(erb_subband_2-2):
            erb_filters[i + 1, bins[i]:bins[i+1]] = (np.arange(bins[i], bins[i+1]) - bins[i] + 1e-12) \
                                                    / (bins[i+1] - bins[i] + 1e-12)
            erb_filters[i + 1, bins[i+1]:bins[i+2]] = (bins[i+2] - np.arange(bins[i+1], bins[i + 2])  + 1e-12) \
                                                      / (bins[i + 2] - bins[i+1] + 1e-12)

        erb_filters[-1, bins[-2]:bins[-1]+1] = 1- erb_filters[-2, bins[-2]:bins[-1]+1]

        erb_filters = erb_filters[:, erb_subband_1:]
        return torch.from_numpy(np.abs(erb_filters))
    # 前向变换
    """
    输入：形状为 (B, C, T, F)的频谱
    处理：
    低频部分（前erb_subband_1个频点）保持原样
    高频部分通过ERB变换压缩到erb_subband_2个频点
    输出：形状为 (B, C, T, erb_subband_1 + erb_subband_2)的ERB频谱
    
    输入频谱 [257个频点]
    ├── 低频部分 [0:32] → 保持原样
    └── 高频部分 [32:257] → 通过ERB变换为64个ERB频点
    输出ERB频谱 [32 + 64 = 96个频点]
    """
    def bm(self, x):
        """x: (B,C,T,F)"""
        x_low = x[..., :self.erb_subband_1]
        x_high = self.erb_fc(x[..., self.erb_subband_1:])
        return torch.cat([x_low, x_high], dim=-1)

    # 逆向变换,将ERB频谱转换回原始频率尺度
    """
    输入ERB频谱 [96个频点]
    ├── 低频部分 [0:32] → 保持原样
    └── ERB高频部分 [32:96] → 转换回225个线性频点
    输出原始频谱 [32 + 225 = 257个频点]
    """
    def bs(self, x_erb):
        """x: (B,C,T,F_erb)"""
        x_erb_low = x_erb[..., :self.erb_subband_1]
        x_erb_high = self.ierb_fc(x_erb[..., self.erb_subband_1:])
        return torch.cat([x_erb_low, x_erb_high], dim=-1)
"""
频率 (Hz)
│
│   低频区（线性）          高频区（ERB转换）
│   ┌────────────┐      ┌──────────────────────┐
│   │            │      │   ERB滤波器1         │
│   │  保持原样   │      │  ┌──────┐           │
│   │            │      │  │      │           │
│   │            │      │  └──────┘           │
│   │            │      │   ERB滤波器2         │
│   │            │      │  ┌──────┐           │
│   │            │      │  │      │           │
│   │            │      │  └──────┘           │
│   └────────────┘      │         ...         │
│                       │   ERB滤波器N         │
│                       │  ┌──────┐           │
│                       │  │      │           │
│                       │  └──────┘           │
│                       └──────────────────────┘
└─────────────────────────────────────────────────>
               频点索引
"""


"""
SFE
在频谱的频率维度上，取每个频点以及其相邻频点，组成局部特征块
原始频谱（频率维度）：
频率索引: 0  1  2  3  4  5  6  ...  F-1
        │  │  │  │  │  │  │       │
        ▼  ▼  ▼  ▼  ▼  ▼  ▼       ▼
       [a, b, c, d, e, f, g, ..., z]

当 kernel_size=3 时，提取的窗口：
窗口0: [a, b, c]  ← 频点0及其相邻频点
窗口1: [b, c, d]  ← 频点1及其相邻频点
窗口2: [c, d, e]  ← 频点2及其相邻频点
...
窗口F-1: [x, y, z, 0, 0]  ← 边缘填充
"""
class SFE(nn.Module):
    """Subband Feature Extraction"""
    def __init__(self, kernel_size=3, stride=1):
        super().__init__()
        self.kernel_size = kernel_size
        # kernel_size = 3：每个窗口包含3个相邻频点
        # stride = 1：每次滑动1个频点
        # padding = (0, (kernel_size - 1) // 2)：在频率维度两侧填充，保持输出大小不变
        self.unfold = nn.Unfold(kernel_size=(1,kernel_size), stride=(1, stride), padding=(0, (kernel_size-1)//2))

    def forward(self, x):
        """x: (B,C,T,F)"""
        """
        x: (B, C, T, F)
        B: batch size (批次大小)
        C: channels (通道数，如实部/虚部或特征维度)
        T: time frames (时间帧数)
        F: frequency bins (频率点数)
        """
        xs = self.unfold(x).reshape(x.shape[0], x.shape[1]*self.kernel_size, x.shape[2], x.shape[3])
        return xs

# 时序循环注意力（Temporal Recurrent Attention, TRA）模块，用于在时间维度上学习注意力权重，动态调整不同时间帧的重要性
# TRA模块通过GRU循环神经网络分析每个时间帧的"能量"特征，生成一个0-1之间的注意力权重，用于加权原始输入。
"""
输入频谱 x: (B, C, T, F)
     ↓
计算每个时间帧的能量: mean(x²) → (B, C, T)
     ↓
GRU分析时间序列模式 → (B, T, 2C)
     ↓
全连接层降维 → (B, T, C)
     ↓
Sigmoid激活 → 注意力权重 (B, C, T, 1)
     ↓
广播相乘: x * attention_weights
     ↓
加权输出
"""
class TRA(nn.Module):
    """Temporal Recurrent Attention"""
    def __init__(self, channels):
        super().__init__()
        self.att_gru = nn.GRU(channels, channels*2, 1, batch_first=True)
        self.att_fc = nn.Linear(channels*2, channels)
        self.att_act = nn.Sigmoid()

    def forward(self, x):
        """x: (B,C,T,F)"""
        """
        x.pow(2)：计算每个频率点的能量（平方）
        torch.mean(..., dim=-1)：在频率维度(F)上求平均
        结果：每个时间帧的能量特征，形状从(B, C, T, F)变为(B, C, T)
        """
        zt = torch.mean(x.pow(2), dim=-1)  # (B,C,T),用整个频带的平均能量表示该时间帧的"强度"
        """
        GRU时序分析。分析时间序列模式，考虑前后帧的依赖关系
        zt.transpose(1,2)：从(B, C, T)变为(B, T, C)，符合GRU输入要求
        self.att_gru：GRU层，输入维度C，输出维度2C
        [0]：取GRU的输出，隐藏状态被丢弃
        """
        at = self.att_gru(zt.transpose(1,2))[0]
        """
        self.att_fc：全连接层，从2C降维到C
        .transpose(1,2)：从(B, T, C)变回(B, C, T)
        Sigmoid()：将权重限制在0-1之间
        """
        at = self.att_fc(at).transpose(1,2)
        at = self.att_act(at)
        At = at[..., None]  # (B,C,T,1) #增加维度 → (B, C, T, 1)

        return x * At  # 注意力权重广播到所有频率点

# 普通通用卷积块
"""
输入 x
    ↓
[卷积/转置卷积] (可选分组)
    ↓
[批量归一化] (稳定训练，加速收敛)
    ↓
[激活函数] (PReLU 或 Tanh)
    ↓
输出
"""
class ConvBlock(nn.Module):
    """
    in_channels：输入通道数
    out_channels：输出通道数
    kernel_size：卷积核大小
    stride：步长
    padding：填充大小
    groups=1：分组卷积的组数
    use_deconv=False：是否使用转置卷积
    is_last=False：是否是最后一层
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups=1, use_deconv=False, is_last=False):
        super().__init__()
        # 根据use_deconv选择普通卷积或转置卷积
        # 支持分组卷积（groups参数）
        conv_module = nn.ConvTranspose2d if use_deconv else nn.Conv2d
        self.conv = conv_module(in_channels, out_channels, kernel_size, stride, padding, groups=groups)
        # 批量归一化和激活函数
        """
        总是使用批量归一化
        激活函数选择：
        最后一层：Tanh()（输出范围[-1, 1]）
        其他层：PReLU()（参数化ReLU）
        """
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.Tanh() if is_last else nn.PReLU()
    # 前向传播：卷积 → 批归一化 → 激活函数
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

# 组时序卷积块
"""
分组处理 + 时序建模的卷积模块
特点包括：
分组处理：将输入通道分成两组分别处理
时序卷积：专门处理时间维度的时间卷积
时序注意力：使用TRA模块进行时间维度加权
通道混洗：促进组间信息交流
工作流程架构：
输入 x: (B, C, T, F)
     ↓
分割为两组: x1, x2 ← 各 (B, C/2, T, F)
     ↓
处理 x1 分支:
     ↓
SFE子带特征提取 → 扩展频带局部特征
     ↓
1x1点卷积 (升维) + BN + PReLU
     ↓
因果填充 (仅在前沿填充)
     ↓
深度可分离时序卷积 + BN + PReLU
     ↓
1x1点卷积 (降维) + BN
     ↓
TRA时序循环注意力 → 时间维度加权
     ↓
x1 处理完成
     ↓
与 x2 合并 ← 通道混洗
     ↓
输出: (B, C, T, F)
"""
class GTConvBlock(nn.Module):
    """Group Temporal Convolution"""
    """
    in_channels：输入总通道数
    hidden_channels：中间隐藏层通道数
    kernel_size：卷积核大小（通常是(K, 1)，K>1处理时间维度）
    stride, padding, dilation：卷积参数
    use_deconv：是否使用转置卷积
    """
    def __init__(self, in_channels, hidden_channels, kernel_size, stride, padding, dilation, use_deconv=False):
        super().__init__()
        self.use_deconv = use_deconv
        # 因果填充计算
        """
        因果卷积（Causal Convolution）的关键
        只在序列的前端填充，保证输出不依赖未来信息
        用于实时音频/语音处理
        """
        self.pad_size = (kernel_size[0]-1) * dilation[0]
        conv_module = nn.ConvTranspose2d if use_deconv else nn.Conv2d

        """
        在频率维度提取局部特征
        输入(B, C/2, T, F)→ 输出(B, 3C/2, T, F)
        """
        self.sfe = SFE(kernel_size=3, stride=1)
        # 1. 点卷积1 (升维)
        self.point_conv1 = conv_module(in_channels//2*3, hidden_channels, 1) # 从 3C/2 升维到 hidden_channels
        self.point_bn1 = nn.BatchNorm2d(hidden_channels)
        self.point_act = nn.PReLU()

        # 2. 深度卷积 (时序处理)
        self.depth_conv = conv_module(hidden_channels, hidden_channels, kernel_size,
                                      stride=stride, padding=padding,
                                      dilation=dilation, groups=hidden_channels) # 分组数=隐藏通道数 → 深度卷积
        self.depth_bn = nn.BatchNorm2d(hidden_channels)
        self.depth_act = nn.PReLU()
        # 3. 点卷积2 (降维)
        self.point_conv2 = conv_module(hidden_channels, in_channels//2, 1) # 降维回 C/2
        self.point_bn2 = nn.BatchNorm2d(in_channels//2)
        # 时序注意力
        # 在时间维度应用注意力,增强重要时间帧的特征
        self.tra = TRA(in_channels//2)

    # 通道混洗
    # 促进组间信息交换,类似ShuffleNet的通道混洗
    def shuffle(self, x1, x2):
        """x1, x2: (B,C,T,F)"""
        x = torch.stack([x1, x2], dim=1)
        x = x.transpose(1, 2).contiguous()  # (B,C,2,T,F)
        x = rearrange(x, 'b c g t f -> b (c g) t f')  # (B,2C,T,F)
        return x

    # 前向传播
    def forward(self, x):
        """x: (B, C, T, F)"""
        # 1.通道分割
        x1, x2 = torch.chunk(x, chunks=2, dim=1)  # 输入(B, C, T, F)→ 两个(B, C/2, T, F)

        # 2.处理x1分支
        # 2.1 SFE子带特征提取
        x1 = self.sfe(x1) # (B, 3C/2, T, F)
        # 2.2 点卷积1
        h1 = self.point_act(self.point_bn1(self.point_conv1(x1))) # (B, hidden, T, F)
        # 2.3 因果填充
        h1 = nn.functional.pad(h1, [0, 0, self.pad_size, 0]) # 只在时间维度前端填充，保持因果性
        # 2.4 深度时序卷积
        h1 = self.depth_act(self.depth_bn(self.depth_conv(h1)))  # (B, hidden, T, F)
        # 2.5 点卷积2
        h1 = self.point_bn2(self.point_conv2(h1))   # (B, C/2, T, F)

        # 3.时序注意力
        h1 = self.tra(h1) # (B, C/2, T, F)

        # 通道混洗合并
        x =  self.shuffle(h1, x2) # (B, C, T, F)

        return x

# 分组循环神经网络
# GRNN 将输入和隐藏状态在特征维度上分割成两组，每组使用独立的GRU处理，最后合并结果
"""
标准GRU:
输入 x: (B, T, D) → GRU → 输出 y: (B, T, H)
                ↓
             隐藏状态 h: (L, B, H)
分组GRNN:
输入 x: (B, T, D) 
     ↓
分割: x1, x2 ← 各 (B, T, D/2)
     ↓
并行GRU: 
    GRU1 处理 x1 → y1: (B, T, H/2)
    GRU2 处理 x2 → y2: (B, T, H/2)
     ↓
合并: y = [y1, y2] → (B, T, H)
"""
class GRNN(nn.Module):
    """Grouped RNN"""
    """
    input_size：输入特征维度
    hidden_size：隐藏状态维度
    num_layers：GRU层数
    batch_first：输入是否为(B, T, D)格式
    bidirectional：是否双向
    """
    def __init__(self, input_size, hidden_size, num_layers=1, batch_first=True, bidirectional=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        # 两个GRU的输入 / 输出维度都是原始维度的一半
        # 共享相同的超参数
        self.rnn1 = nn.GRU(input_size//2, hidden_size//2, num_layers, batch_first=batch_first, bidirectional=bidirectional)
        self.rnn2 = nn.GRU(input_size//2, hidden_size//2, num_layers, batch_first=batch_first, bidirectional=bidirectional)

    # 前向传播
    def forward(self, x, h=None):
        """
        x: (B, seq_length, input_size)
        h: (num_layers, B, hidden_size)
        """
        # 1. 初始化隐藏状态
        if h== None:
            if self.bidirectional:
                h = torch.zeros(self.num_layers*2, x.shape[0], self.hidden_size, device=x.device)
            else:
                h = torch.zeros(self.num_layers, x.shape[0], self.hidden_size, device=x.device)
        # 2. 分割输入和隐藏状态
        x1, x2 = torch.chunk(x, chunks=2, dim=-1) # 特征维度分割
        h1, h2 = torch.chunk(h, chunks=2, dim=-1) # 隐藏状态分割
        h1, h2 = h1.contiguous(), h2.contiguous() # 确保内存连续
        # 3. 并行GRU处理
        y1, h1 = self.rnn1(x1, h1)
        y2, h2 = self.rnn2(x2, h2)
        # 4. 合并结果
        y = torch.cat([y1, y2], dim=-1)
        h = torch.cat([h1, h2], dim=-1)
        return y, h

# 分组双路径循环神经网络，序列建模模块，结合了组内（Intra）和组间（Inter）两个维度的时序建模
"""
DPGRNN 实现了双路径RNN架构，这是一种在音频/语音处理中非常有效的技术：
Intra-path（组内路径）：在每个时间帧内，沿频率维度建模
Inter-path（组间路径）：在每个频率上，沿时间维度建模

原始输入: (B, C, T, F)  [批次, 通道, 时间, 频率]
    ↓
Intra-path（频率维度建模）:
    将时间维度视为批次 → 处理每个时间帧内的频率序列
    (B, C, T, F) → 重组为 (B×T, F, C) → 在频率维度应用RNN
    
Inter-path（时间维度建模）:
    将频率维度视为批次 → 处理每个频率点上的时间序列  
    (B, C, T, F) → 重组为 (B×F, T, C) → 在时间维度应用RNN
    
原始输入频谱: (B, C, T, F)
    时间轴(T) → 100帧
    频率轴(F) → 257个频点
    
Intra-path处理:
    ├── 时间帧0: [freq0, freq1, freq2, ..., freq256] → RNN处理
    ├── 时间帧1: [freq0, freq1, freq2, ..., freq256] → RNN处理
    ├── ...
    └── 时间帧99: [freq0, freq1, freq2, ..., freq256] → RNN处理
    总共 B×T 个频率序列

Inter-path处理:
    ├── 频率点0: [time0, time1, time2, ..., time99] → RNN处理  
    ├── 频率点1: [time0, time1, time2, ..., time99] → RNN处理
    ├── ...
    └── 频率点256: [time0, time1, time2, ..., time99] → RNN处理
    总共 B×F 个时间序列
"""
class DPGRNN(nn.Module):
    """Grouped Dual-path RNN"""
    def __init__(self, input_size, width, hidden_size, **kwargs):
        super(DPGRNN, self).__init__(**kwargs)
        self.input_size = input_size # 输入特征维度 (C)
        self.width = width           # 频率点数 (F)
        self.hidden_size = hidden_size # 隐藏层维度
        # 组内路径
        """
        在频率维度应用双向GRNN
        每个时间帧独立处理
        捕获频率间的依赖关系
        """
        self.intra_rnn = GRNN(input_size=input_size, hidden_size=hidden_size//2, bidirectional=True)
        self.intra_fc = nn.Linear(hidden_size, hidden_size)
        self.intra_ln = nn.LayerNorm((width, hidden_size), eps=1e-8)

        # 组间路径
        """
        在时间维度应用单向GRNN
        每个频率点独立处理
        捕获时间上的依赖关系
        """
        self.inter_rnn = GRNN(input_size=input_size, hidden_size=hidden_size, bidirectional=False)
        self.inter_fc = nn.Linear(hidden_size, hidden_size)
        self.inter_ln = nn.LayerNorm(((width, hidden_size)), eps=1e-8)

    # 前向传播
    def forward(self, x):
        """x: (B, C, T, F)"""
        ## Intra RNN
        # 1.准备输入
        x = x.permute(0, 2, 3, 1)  # (B,T,F,C)
        # 2.Intra-path（频率维度建模）
        # 重组：将时间维度展平到批次维度
        # (B, T, F, C) → (B×T, F, C)
        # 现在可以认为有 B×T 个独立的序列，每个序列长度是 F（频率点）
        intra_x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])  # (B*T,F,C)

        # GRNN处理频率序列
        intra_x = self.intra_rnn(intra_x)[0]  # (B*T,F,C) # (B×T, F, hidden_size)
        intra_x = self.intra_fc(intra_x)      # (B*T,F,C) # (B×T, F, hidden_size)
        # 恢复形状
        intra_x = intra_x.reshape(x.shape[0], -1, self.width, self.hidden_size) # (B,T,F,C) # (B×T, F, hidden_size) → (B, T, F, hidden_size)
        # 层归一化和残差连接
        intra_x = self.intra_ln(intra_x)
        intra_out = torch.add(x, intra_x) # 残差连接

        ## Inter RNN
        # 3.Inter-path（时间维度建模）
        # 转置：准备时间序列
        x = intra_out.permute(0,2,1,3)  # (B,F,T,C) # (B, T, F, C) → (B, F, T, C)
        # 现在每个频率点有一个时间序列

        # 重组：将频率维度展平到批次维度
        inter_x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3]) # (B, F, T, C) → (B×F, T, C)

        # GRNN处理时间序列
        inter_x = self.inter_rnn(inter_x)[0]  # (B*F,T,C) # (B×F, T, hidden_size)
        inter_x = self.inter_fc(inter_x)      # (B*F,T,C) # (B×F, T, hidden_size)
        # 恢复形状
        inter_x = inter_x.reshape(x.shape[0], self.width, -1, self.hidden_size) # (B,F,T,C) # (B×F, T, hidden_size) → (B, F, T, hidden_size)
        inter_x = inter_x.permute(0,2,1,3)   # (B,T,F,C) # (B, F, T, hidden_size) → (B, T, F, hidden_size)
        # 层归一化和残差连接
        inter_x = self.inter_ln(inter_x)
        inter_out = torch.add(intra_out, inter_x) # 残差连接
        # 4. 恢复输出格式
        dual_out = inter_out.permute(0,3,1,2)  # (B,C,T,F) # (B, T, F, C) → (B, C, T, F)

        return dual_out

# 音频编码器
# 多层级联的特征提取网络
"""
结合了：
标准卷积块：下采样和初始特征提取
分组卷积：参数效率
组时序卷积块（GTConvBlock）：时序建模和因果处理
空洞卷积：扩大感受野

输入: (B, 3×3, T, F)  [经过SFE处理后的频谱]
     ↓
第1层: ConvBlock → 下采样频率维度2倍
     ↓
第2层: ConvBlock (分组卷积) → 进一步下采样
     ↓
第3层: GTConvBlock (标准空洞) → 时序建模
     ↓  
第4层: GTConvBlock (空洞2) → 扩大时间感受野
     ↓
第5层: GTConvBlock (空洞5) → 更大的时间感受野
     ↓
输出: 编码特征 + 各层输出（用于跳跃连接）
"""
class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.en_convs = nn.ModuleList([
            # 第一层处理：标准卷积下采样
            #
            # 输入：9通道 → 输出：16通道
            # 卷积核：(1,5)→ 高度1（时间维度），宽度5（频率维度）
            # 步长：(1,2)→ 时间维度不变，频率维度下采样2倍
            # 填充：(0,2)→ 时间不填充，频率填充2
            # 作用：频率维度下采样，提取频带特征
            #
            ConvBlock(3*3, 16, (1,5), stride=(1,2), padding=(0,2), use_deconv=False, is_last=False),
            # 第二层处理：分组卷积下采样
            # 输入输出：16通道 → 16通道
            # 分组数：2 → 参数减少一半
            # 同样频率下采样2倍
            # 作用：进一步压缩频率维度，分组减少计算量
            ConvBlock(16, 16, (1,5), stride=(1,2), padding=(0,2), groups=2, use_deconv=False, is_last=False),
            # 3-5层时序卷积
            # 第三层： 标准空洞
            GTConvBlock(16, 16, (3,3), stride=(1,1), padding=(0,1), dilation=(1,1), use_deconv=False),
            # 第四层： 空洞2
            GTConvBlock(16, 16, (3,3), stride=(1,1), padding=(0,1), dilation=(2,1), use_deconv=False),
            # 第五层： 空洞5
            GTConvBlock(16, 16, (3,3), stride=(1,1), padding=(0,1), dilation=(5,1), use_deconv=False)
            # 共同特点：
            # 输入输出：16通道 → 16通道
            # 卷积核：(3, 3)→ 同时处理时间和频率
            # 步长：(1, 1)→ 保持分辨率
            # 填充：(0, 1)→ 时间维度因果填充，频率维度填充1
            # 不同点：空洞率递增(1, 1) → (2, 1) → (5, 1)
        ])
        """
        假设输入：（B,9,T,F）
        层数  | 操作                    | 输出形状        | 频率变化
        -----|-------------------------|----------------|----------
        输入 | -                       | (B, 9, T, F)   | -
        1    | ConvBlock 下采样2倍     | (B, 16, T, F/2)| F→F/2
        2    | ConvBlock 下采样2倍     | (B, 16, T, F/4)| F/2→F/4
        3    | GTConvBlock (空洞1)     | (B, 16, T, F/4)| 保持
        4    | GTConvBlock (空洞2)     | (B, 16, T, F/4)| 保持  
        5    | GTConvBlock (空洞5)     | (B, 16, T, F/4)| 保持
        """

    def forward(self, x):
        en_outs = [] # 保存各层输出，用于解码器跳跃连接
        for i in range(len(self.en_convs)):
            x = self.en_convs[i](x)  # 逐层处理
            en_outs.append(x)        # 保存该层输出
        return x, en_outs   # 返回最终输出和各层中间特征

# 音频解码器
"""
解码器是编码器的逆向过程，负责：
上采样恢复频率分辨率
结合跳跃连接恢复细节
时序特征细化
输出最终结果

输入: (B, 16, T, F/4)  ← 编码器输出/瓶颈层输出
     ↓
第1层: GTConvBlock (空洞5, 转置卷积) + 跳跃连接5
     ↓
第2层: GTConvBlock (空洞2, 转置卷积) + 跳跃连接4  
     ↓
第3层: GTConvBlock (空洞1, 转置卷积) + 跳跃连接3
     ↓
第4层: ConvBlock (转置卷积, 分组) 上采样2倍 + 跳跃连接2
     ↓
第5层: ConvBlock (转置卷积) 上采样2倍 + 跳跃连接1
     ↓
输出: (B, 2, T, F)  ← 恢复原始分辨率

编码器 (下采样路径)        解码器 (上采样路径)
ConvBlock(9→16) 下采样2×  ←→ ConvBlock(16→2) 上采样2×
ConvBlock(16→16) 下采样2× ←→ ConvBlock(16→16) 上采样2×
GTConvBlock(空洞1)         ←→ GTConvBlock(空洞1, 转置)
GTConvBlock(空洞2)         ←→ GTConvBlock(空洞2, 转置)  
GTConvBlock(空洞5)         ←→ GTConvBlock(空洞5, 转置)

假设输入解码器：(B, 16, T, F/4)
层数 | 操作                    | 输出形状        | 频率变化 | 跳跃连接来源
----|-------------------------|----------------|----------|-------------
输入 | -                       | (B, 16, T, F/4)| -        | -
1    | GTConvBlock (空洞5)     | (B, 16, T, F/4)| 保持     | 编码器第5层
2    | GTConvBlock (空洞2)     | (B, 16, T, F/4)| 保持     | 编码器第4层
3    | GTConvBlock (空洞1)     | (B, 16, T, F/4)| 保持     | 编码器第3层
4    | ConvBlock 上采样2倍     | (B, 16, T, F/2)| F/4→F/2  | 编码器第2层
5    | ConvBlock 上采样2倍     | (B, 2, T, F)   | F/2→F    | 编码器第1层
"""
class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.de_convs = nn.ModuleList([
            # use_deconv = True：使用转置卷积（上采样）
            # 空洞率递减：5 → 2 → 1（与编码器相反）
            # 填充计算：padding = (2×dilation, 1)
            # 确保输出大小匹配

            # 第1层：空洞5，转置卷积
            # padding=(10,1): 时间维度填充10，频率维度填充1
            GTConvBlock(16, 16, (3,3), stride=(1,1), padding=(2*5,1), dilation=(5,1), use_deconv=True),
            # 第2层：空洞2，转置卷积
            # padding=(4,1)
            GTConvBlock(16, 16, (3,3), stride=(1,1), padding=(2*2,1), dilation=(2,1), use_deconv=True),
            # 第3层：空洞1，转置卷积
            # padding=(2,1)
            GTConvBlock(16, 16, (3,3), stride=(1,1), padding=(2*1,1), dilation=(1,1), use_deconv=True),
            # 第4层：分组转置卷积，上采样2倍
            # stride=(1,2): 频率维度上采样2倍
            ConvBlock(16, 16, (1,5), stride=(1,2), padding=(0,2), groups=2, use_deconv=True, is_last=False),
            # 第5层：转置卷积，上采样2倍，输出层
            # 输出2通道（实部和虚部），Tanh激活
            ConvBlock(16, 2, (1,5), stride=(1,2), padding=(0,2), use_deconv=True, is_last=True)
        ])

    """
    跳跃连接机制
    # 编码器输出: en_outs = [en1, en2, en3, en4, en5]
    # 解码器处理顺序:
    # 第1步: x = de1(x + en5)  # 最深层特征
    # 第2步: x = de2(x + en4)  # 次深层特征  
    # 第3步: x = de3(x + en3)  # 中间层特征
    # 第4步: x = de4(x + en2)  # 浅层特征
    # 第5步: x = de5(x + en1)  # 最浅层特征
    """
    def forward(self, x, en_outs):
        N_layers = len(self.de_convs) # 5
        # 关键：跳跃连接
        # en_outs[N_layers-1-i] 获取对应的编码器层输出
        # 第1层解码器 ← 第5层编码器
        # 第2层解码器 ← 第4层编码器
        # 第3层解码器 ← 第3层编码器
        # 第4层解码器 ← 第2层编码器
        # 第5层解码器 ← 第1层编码器
        for i in range(N_layers):
            x = self.de_convs[i](x + en_outs[N_layers-1-i])
        return x

# 复数比值掩码（Complex Ratio Mask, CRM）模块，用于在复数域应用掩码进行语音增强
# 将模型预测的掩码应用到输入的复数频谱上
class Mask(nn.Module):
    """Complex Ratio Mask"""
    def __init__(self):
        super().__init__()

    def forward(self, mask, spec):
        # 输入:
        # mask: (B, 2, T, F)  ← 预测的复数掩码 [实部, 虚部]
        # spec: (B, 2, T, F)  ← 输入的复数频谱 [实部, 虚部]

        # 复数乘法:
        s_real = spec[:,0] * mask[:,0] - spec[:,1] * mask[:,1] # 实部: ap - bq
        s_imag = spec[:,1] * mask[:,0] + spec[:,0] * mask[:,1] # 虚部: aq + bp
        s = torch.stack([s_real, s_imag], dim=1)  # (B,2,T,F)
        return s


class GTCRN(nn.Module):
    def __init__(self):
        super().__init__()
        self.erb = ERB(65, 64)
        self.sfe = SFE(3, 1)

        self.encoder = Encoder()

        self.dpgrnn1 = DPGRNN(16, 33, 16)
        self.dpgrnn2 = DPGRNN(16, 33, 16)

        self.decoder = Decoder()

        self.mask = Mask()

    def forward(self, spec):
        """
        spec: (B, F, T, 2)
        """
        spec_ref = spec  # (B,F,T,2)

        spec_real = spec[..., 0].permute(0,2,1)
        spec_imag = spec[..., 1].permute(0,2,1)
        spec_mag = torch.sqrt(spec_real**2 + spec_imag**2 + 1e-12)
        feat = torch.stack([spec_mag, spec_real, spec_imag], dim=1)  # (B,3,T,257)

        feat = self.erb.bm(feat)  # (B,3,T,129)
        feat = self.sfe(feat)     # (B,9,T,129)

        feat, en_outs = self.encoder(feat)

        feat = self.dpgrnn1(feat) # (B,16,T,33)
        feat = self.dpgrnn2(feat) # (B,16,T,33)

        m_feat = self.decoder(feat, en_outs)

        m = self.erb.bs(m_feat)

        spec_enh = self.mask(m, spec_ref.permute(0,3,2,1)) # (B,2,T,F)
        spec_enh = spec_enh.permute(0,3,2,1)  # (B,F,T,2)

        return spec_enh


if __name__ == "__main__":
    model = GTCRN().eval()

    """complexity count"""
    from ptflops import get_model_complexity_info

    # 根据输入形状[257,63,2]判断这是处理STFT频谱的模型，257 = 512/2 + 1(单边频谱),63:时间帧数,2:实部和虚部两部分组成(复数分为两个实数通道)
    flops, params = get_model_complexity_info(model, (257, 63, 2), as_strings=True,
                                              print_per_layer_stat=True, verbose=True)
    print(flops, params)

    """causality check"""
    a = torch.randn(1, 16000) # 前部音频
    b = torch.randn(1, 16000) # 后部音频——1
    c = torch.randn(1, 16000) # 后部音频——2
    # 创建两个相似音频（将上面三端音频组成不同的两段）
    x1 = torch.cat([a, b], dim=1)
    x2 = torch.cat([a, c], dim=1)
    print(x1.shape)
    # n_fft: FFT大小；hop_length: 帧移（50%重叠）；win_len:窗口长度;       平方根汉宁窗  ;                    是否返回复数频谱
    spec1_complex = torch.stft(x1, 512, 256, 512, torch.hann_window(512).pow(0.5), return_complex=False)
    spec2_complex = torch.stft(x2, 512, 256, 512, torch.hann_window(512).pow(0.5), return_complex=False)
    print(spec1_complex.shape)

    y1 = model(spec1_complex)[0]
    y2 = model(spec2_complex)[0]
    y1 = torch.view_as_complex(y1.contiguous())
    y2 = torch.view_as_complex(y2.contiguous())


    # print(x2[0].shape)
    y1 = torch.istft(y1, 512, 256, 512, torch.hann_window(512).pow(0.5), return_complex=False)
    y2 = torch.istft(y2, 512, 256, 512, torch.hann_window(512).pow(0.5), return_complex=False)

    print((y1[:16000-256*2] - y2[:16000-256*2]).abs().max())
    print((y1[16000:] - y2[16000:]).abs().max())

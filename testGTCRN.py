# train_gtcrn_no_torchaudio.py
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import json
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# 检查并安装必要库
required_libs = ['soundfile', 'librosa']
missing_libs = []

for lib in required_libs:
    try:
        __import__(lib)
        print(f"✓ {lib} 已安装")
    except ImportError:
        missing_libs.append(lib)
        print(f"✗ {lib} 未安装")

if missing_libs:
    print(f"\n安装缺少的库: {missing_libs}")
    for lib in missing_libs:
        os.system(f"pip install {lib}")

    # 重新导入
    for lib in missing_libs:
        try:
            __import__(lib)
            print(f"✓ {lib} 安装成功")
        except:
            print(f"✗ {lib} 安装失败，请手动安装")
            sys.exit(1)

import soundfile as sf
import librosa


class AudioProcessor:
    """音频处理器，使用soundfile和librosa"""

    def __init__(self, sample_rate=16000, n_fft=512, hop_length=256):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length

    def load_audio(self, audio_path, target_sr=None, duration=None):
        """加载音频文件"""
        target_sr = target_sr or self.sample_rate

        try:
            # 使用librosa加载音频
            audio, sr = librosa.load(audio_path, sr=target_sr, duration=duration)

            # 转换为torch张量
            audio_tensor = torch.FloatTensor(audio)

            return audio_tensor.unsqueeze(0)  # [1, samples]

        except Exception as e:
            print(f"加载音频失败 {audio_path}: {e}")
            # 返回静音
            samples = int((duration or 1.0) * target_sr)
            return torch.zeros(1, samples)

    def compute_stft(self, waveform):
        """计算STFT"""
        if len(waveform.shape) == 1:
            waveform = waveform.unsqueeze(0)

        # 使用PyTorch的STFT
        spec = torch.stft(waveform,
                          n_fft=self.n_fft,
                          hop_length=self.hop_length,
                          win_length=self.n_fft,
                          window=torch.hann_window(self.n_fft).to(waveform.device),
                          center=True,
                          pad_mode='reflect',
                          normalized=False,
                          onesided=True,
                          return_complex=True)
        return spec

    def compute_istft(self, spec, length=None):
        """计算逆STFT"""
        waveform = torch.istft(spec,
                               n_fft=self.n_fft,
                               hop_length=self.hop_length,
                               win_length=self.n_fft,
                               window=torch.hann_window(self.n_fft).to(spec.device),
                               center=True,
                               normalized=False,
                               onesided=True,
                               length=length,
                               return_complex=False)
        return waveform


class CleanAudioDataset(Dataset):
    """干净的音频数据集，不使用torchaudio"""

    def __init__(self, clean_dir, noisy_dir,
                 sample_rate=16000, n_fft=512, hop_length=256,
                 duration=4.0, max_samples=None, test_mode=False):
        """
        Args:
            clean_dir: 干净语音目录
            noisy_dir: 带噪语音目录
            duration: 音频片段长度（秒）
            test_mode: 测试模式，不进行数据增强
        """
        self.clean_dir = Path(clean_dir)
        self.noisy_dir = Path(noisy_dir)
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.duration = duration
        self.segment_samples = int(duration * sample_rate)
        self.test_mode = test_mode

        # 音频处理器
        self.processor = AudioProcessor(sample_rate, n_fft, hop_length)

        # 获取文件列表
        self.clean_files = sorted(list(self.clean_dir.glob("*.wav")))
        if not self.clean_files:
            # 尝试其他格式
            for ext in ['.flac', '.mp3']:
                files = list(self.clean_dir.glob(f"*{ext}"))
                if files:
                    self.clean_files.extend(sorted(files))
                    print(f"找到 {len(files)} 个 {ext} 文件")

        if not self.clean_files:
            raise FileNotFoundError(f"在 {clean_dir} 中找不到音频文件")

        # 匹配带噪文件
        self.noisy_files = []
        valid_clean_files = []

        for clean_file in self.clean_files:
            # 尝试相同的文件名
            noisy_file = self.noisy_dir / clean_file.name
            if noisy_file.exists():
                self.noisy_files.append(noisy_file)
                valid_clean_files.append(clean_file)
            else:
                # 尝试不同的扩展名
                for ext in ['.wav', '.flac', '.mp3']:
                    noisy_file = self.noisy_dir / f"{clean_file.stem}{ext}"
                    if noisy_file.exists():
                        self.noisy_files.append(noisy_file)
                        valid_clean_files.append(clean_file)
                        break

        self.clean_files = valid_clean_files

        if max_samples:
            self.clean_files = self.clean_files[:max_samples]
            self.noisy_files = self.noisy_files[:max_samples]

        print(f"成功匹配 {len(self.clean_files)} 个音频对")

        # 预加载音频长度
        self.audio_lengths = []
        for clean_file in self.clean_files:
            try:
                info = sf.info(str(clean_file))
                self.audio_lengths.append(info.frames)
            except:
                # 如果获取失败，使用默认值
                self.audio_lengths.append(self.segment_samples)

    def __len__(self):
        return len(self.clean_files)

    def __getitem__(self, idx):
        try:
            clean_path = self.clean_files[idx]
            noisy_path = self.noisy_files[idx]

            # 获取音频长度
            audio_length = self.audio_lengths[idx]
            sr_ratio = self.sample_rate / 16000  # 假设原始是16kHz

            # 计算可用的样本数
            available_samples = int(audio_length * sr_ratio)

            if available_samples > self.segment_samples:
                # 随机裁剪
                start_sample = np.random.randint(0, available_samples - self.segment_samples)
                # 加载指定片段
                clean_wav = self.processor.load_audio(
                    str(clean_path),
                    target_sr=self.sample_rate,
                    duration=None
                )
                noisy_wav = self.processor.load_audio(
                    str(noisy_path),
                    target_sr=self.sample_rate,
                    duration=None
                )

                # 裁剪
                clean_wav = clean_wav[:, start_sample:start_sample + self.segment_samples]
                noisy_wav = noisy_wav[:, start_sample:start_sample + self.segment_samples]
            else:
                # 加载整个音频
                clean_wav = self.processor.load_audio(
                    str(clean_path),
                    target_sr=self.sample_rate,
                    duration=self.duration
                )
                noisy_wav = self.processor.load_audio(
                    str(noisy_path),
                    target_sr=self.sample_rate,
                    duration=self.duration
                )

            # 确保长度一致
            min_len = min(clean_wav.shape[-1], noisy_wav.shape[-1])
            if min_len < self.segment_samples:
                # 填充
                clean_wav = F.pad(clean_wav, (0, self.segment_samples - min_len))
                noisy_wav = F.pad(noisy_wav, (0, self.segment_samples - min_len))
            else:
                clean_wav = clean_wav[:, :self.segment_samples]
                noisy_wav = noisy_wav[:, :self.segment_samples]

            # 数据增强（仅在训练时）
            if not self.test_mode:
                clean_wav, noisy_wav = self.data_augment(clean_wav, noisy_wav)

            # 计算STFT
            clean_spec = self.processor.compute_stft(clean_wav)
            noisy_spec = self.processor.compute_stft(noisy_wav)

            # 转换为 (F, T, 2) 格式
            clean_spec = torch.view_as_real(clean_spec).squeeze(0)  # (F, T, 2)
            noisy_spec = torch.view_as_real(noisy_spec).squeeze(0)  # (F, T, 2)

            return {
                'clean_spec': clean_spec,
                'noisy_spec': noisy_spec,
                'clean_wav': clean_wav.squeeze(),
                'noisy_wav': noisy_wav.squeeze(),
                'filename': clean_path.stem
            }

        except Exception as e:
            print(f"处理样本 {idx} 失败: {e}")
            import traceback
            traceback.print_exc()

            # 返回静音样本
            clean_wav = torch.zeros(1, self.segment_samples)
            noisy_wav = torch.zeros(1, self.segment_samples)

            clean_spec = self.processor.compute_stft(clean_wav)
            noisy_spec = self.processor.compute_stft(noisy_wav)

            clean_spec = torch.view_as_real(clean_spec).squeeze(0)
            noisy_spec = torch.view_as_real(noisy_spec).squeeze(0)

            return {
                'clean_spec': clean_spec,
                'noisy_spec': noisy_spec,
                'clean_wav': clean_wav.squeeze(),
                'noisy_wav': noisy_wav.squeeze(),
                'filename': f'error_{idx}'
            }

    def data_augment(self, clean_wav, noisy_wav):
        """数据增强"""
        # 随机增益
        if np.random.random() < 0.3:
            gain = np.random.uniform(0.7, 1.3)
            clean_wav = clean_wav * gain
            noisy_wav = noisy_wav * gain

        return clean_wav, noisy_wav


def train_gtcrn():
    """训练GTCRN模型"""
    # 配置
    config = {
        'sample_rate': 16000,
        'n_fft': 512,
        'hop_length': 256,
        'duration': 2.0,  # 2秒片段

        'batch_size': 2,  # 小批次，避免内存不足
        'epochs': 20,
        'lr': 1e-3,
        'weight_decay': 1e-4,

        'train_clean': './data/train/clean',
        'train_noisy': './data/train/noisy',
        'val_clean': './data/val/clean',
        'val_noisy': './data/val/noisy',

        'checkpoint_dir': './checkpoints',
        'log_dir': './logs',

        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    }

    # 创建目录
    Path(config['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
    Path(config['log_dir']).mkdir(parents=True, exist_ok=True)

    print(f"使用设备: {config['device']}")
    print(f"配置: {json.dumps(config, indent=2, ensure_ascii=False)}")

    # 检查数据目录
    for dir_type in ['train_clean', 'train_noisy', 'val_clean', 'val_noisy']:
        dir_path = Path(config[dir_type])
        if not dir_path.exists():
            print(f"警告: 目录不存在 {dir_path}")
            # 创建示例数据
            if 'train' in dir_type:
                print("创建示例数据...")
                create_sample_data()
            else:
                # 对于验证集，如果不存在，使用训练集
                print(f"使用训练集作为验证集")
                config[dir_type] = config[dir_type.replace('val', 'train')]

    # 创建数据集
    print("\n创建数据集...")
    train_dataset = CleanAudioDataset(
        clean_dir=config['train_clean'],
        noisy_dir=config['train_noisy'],
        sample_rate=config['sample_rate'],
        n_fft=config['n_fft'],
        hop_length=config['hop_length'],
        duration=config['duration'],
        max_samples=20,  # 限制样本数，快速测试
        test_mode=False
    )

    val_dataset = CleanAudioDataset(
        clean_dir=config['val_clean'],
        noisy_dir=config['val_noisy'],
        sample_rate=config['sample_rate'],
        n_fft=config['n_fft'],
        hop_length=config['hop_length'],
        duration=config['duration'],
        max_samples=5,
        test_mode=True
    )

    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")

    if len(train_dataset) == 0:
        print("错误: 训练集为空!")
        return

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0,  # Windows上设为0
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    # 创建模型
    device = torch.device(config['device'])
    from gtcrn import GTCRN
    model = GTCRN().to(device)

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数量:")
    print(f"  总参数: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")

    # 优化器
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay']
    )

    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=3,
        # verbose=True
    )

    # 损失函数
    criterion = nn.L1Loss()

    # 训练历史
    history = {
        'train_loss': [],
        'val_loss': [],
        'learning_rate': []
    }

    best_val_loss = float('inf')

    # 训练循环
    print("\n开始训练...")
    for epoch in range(config['epochs']):
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch + 1}/{config['epochs']}")
        print(f"{'=' * 60}")

        # 训练阶段
        model.train()
        train_loss = 0
        train_bar = tqdm(train_loader, desc='训练')

        for batch_idx, batch in enumerate(train_bar):
            # 获取数据
            noisy_spec = batch['noisy_spec'].to(device)
            clean_spec = batch['clean_spec'].to(device)

            # 前向传播
            optimizer.zero_grad()
            enhanced_spec = model(noisy_spec)

            # 计算损失
            loss = criterion(enhanced_spec, clean_spec)

            # 反向传播
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

            optimizer.step()

            # 记录
            train_loss += loss.item()

            # 更新进度条
            if batch_idx % 5 == 0:
                train_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'lr': f'{optimizer.param_groups[0]["lr"]:.6f}'
                })

        avg_train_loss = train_loss / len(train_loader)
        history['train_loss'].append(avg_train_loss)

        # 验证阶段
        model.eval()
        val_loss = 0
        val_bar = tqdm(val_loader, desc='验证')

        with torch.no_grad():
            for batch in val_bar:
                noisy_spec = batch['noisy_spec'].to(device)
                clean_spec = batch['clean_spec'].to(device)

                enhanced_spec = model(noisy_spec)
                loss = criterion(enhanced_spec, clean_spec)

                val_loss += loss.item()
                val_bar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_val_loss = val_loss / len(val_loader)
        history['val_loss'].append(avg_val_loss)

        # 更新学习率
        scheduler.step(avg_val_loss)

        # 记录学习率
        current_lr = optimizer.param_groups[0]['lr']
        history['learning_rate'].append(current_lr)

        # 打印结果
        print(f"\nEpoch {epoch + 1} 结果:")
        print(f"  训练损失: {avg_train_loss:.6f}")
        print(f"  验证损失: {avg_val_loss:.6f}")
        print(f"  学习率: {current_lr:.6f}")

        # 保存检查点
        # checkpoint_path = f"{config['checkpoint_dir']}/checkpoint_epoch_{epoch + 1:03d}.tar"
        # torch.save({
        #     'epoch': epoch + 1,
        #     'model_state_dict': model.state_dict(),
        #     'optimizer_state_dict': optimizer.state_dict(),
        #     'scheduler_state_dict': scheduler.state_dict(),
        #     'train_loss': avg_train_loss,
        #     'val_loss': avg_val_loss,
        #     'config': config
        # }, checkpoint_path)
        # 保存检查点（.tar格式）
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'best_val_loss': best_val_loss,
            'config': config,
            'model_class': 'GTCRN',
            'model_args': {},
            'history': history
        }

        checkpoint_path = f"{config['checkpoint_dir']}/checkpoint_epoch_{epoch + 1:03d}.tar"
        torch.save(checkpoint, checkpoint_path)

        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_checkpoint = checkpoint.copy()
            best_checkpoint['is_best'] = True
            torch.save(best_checkpoint, f"{config['checkpoint_dir']}/best_model.tar")
            print(f"✓ 新的最佳模型: {best_val_loss:.4f}")

        # 每5个epoch保存一次训练曲线
        if (epoch + 1) % 5 == 0:
            plot_training_history(history, config['log_dir'], epoch + 1)

        # 保存历史记录
        with open(f"{config['log_dir']}/training_history.json", 'w') as f:
            json.dump({k: [float(x) for x in v] for k, v in history.items()}, f, indent=2)

    print(f"\n{'=' * 60}")
    print("训练完成!")
    print(f"最佳验证损失: {best_val_loss:.6f}")
    print(f"模型保存在: {config['checkpoint_dir']}")
    print(f"日志保存在: {config['log_dir']}")

    return model, history


def plot_training_history(history, log_dir, epoch):
    """绘制训练曲线"""
    plt.figure(figsize=(12, 4))

    # 损失曲线
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], 'b-', label='训练损失', linewidth=2)
    plt.plot(history['val_loss'], 'r-', label='验证损失', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('损失')
    plt.title('训练和验证损失')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 学习率曲线
    plt.subplot(1, 2, 2)
    plt.plot(history['learning_rate'], 'g-', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('学习率')
    plt.title('学习率变化')
    plt.yscale('log')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{log_dir}/training_history_epoch_{epoch:03d}.png", dpi=150, bbox_inches='tight')
    plt.close()


def create_sample_data():
    """创建示例数据"""
    import numpy as np
    from pathlib import Path

    sr = 16000
    duration = 5.0
    samples = int(sr * duration)

    # 创建目录
    dirs = [
        './data/train/clean',
        './data/train/noisy',
        './data/val/clean',
        './data/val/noisy'
    ]

    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)

    # 创建10个训练样本
    for i in range(10):
        t = np.linspace(0, duration, samples)

        # 干净语音
        clean = 0.5 * np.sin(2 * np.pi * 220 * t)
        clean += 0.3 * np.sin(2 * np.pi * 440 * t)

        # 添加噪声
        noise = 0.2 * np.random.randn(samples)
        noisy = clean + noise

        # 保存
        sf.write(f'./data/train/clean/sample_{i:02d}.wav', clean, sr)
        sf.write(f'./data/train/noisy/sample_{i:02d}.wav', noisy, sr)

    # 创建2个验证样本
    for i in range(2):
        t = np.linspace(0, duration, samples)

        clean = 0.5 * np.sin(2 * np.pi * 330 * t)
        clean += 0.3 * np.sin(2 * np.pi * 660 * t)

        noise = 0.2 * np.random.randn(samples)
        noisy = clean + noise

        sf.write(f'./data/val/clean/val_{i:02d}.wav', clean, sr)
        sf.write(f'./data/val/noisy/val_{i:02d}.wav', noisy, sr)

    print("示例数据创建完成!")


def test_model_inference(model_path='./checkpoints/best_model.pth'):
    """测试模型推理"""
    import librosa
    import soundfile as sf

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载模型
    from gtcrn import GTCRN
    model = GTCRN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 音频处理器
    processor = AudioProcessor(sample_rate=16000, n_fft=512, hop_length=256)

    # 加载测试音频
    test_audio_path = './data/test/ManA_KaiYue500X_speaker.wav'
    if not Path(test_audio_path).exists():
        # 如果没有测试音频，使用一个训练样本
        test_audio_path = './data/train/noisy/sample_00.wav'

    if Path(test_audio_path).exists():
        print(f"处理音频: {test_audio_path}")

        # 加载音频
        noisy_wav = processor.load_audio(test_audio_path, duration=4.0)

        # 计算STFT
        noisy_spec = processor.compute_stft(noisy_wav)
        noisy_spec_tensor = torch.view_as_real(noisy_spec).squeeze(0).unsqueeze(0)  # [1, F, T, 2]

        # 推理
        with torch.no_grad():
            enhanced_spec = model(noisy_spec_tensor.to(device))

        # 转换回复数
        enhanced_complex = torch.view_as_complex(enhanced_spec.permute(0, 2, 1, 3).contiguous())

        # ISTFT
        window = torch.hann_window(512).to(device)
        enhanced_wav = torch.istft(enhanced_complex,n_fft=512, hop_length=256,win_length=512,
            window=window,
            center=True,
            normalized=False,
            onesided=True,
            length=noisy_wav.shape[-1],
            return_complex=False)
        # (
            # processor.compute_istft(enhanced_complex.squeeze(0), length=noisy_wav.shape[-1]))

        # 保存结果
        output_path = './results/enhanced_sample.wav'
        Path('./results').mkdir(exist_ok=True)

        enhanced_wav_np = enhanced_wav.squeeze().cpu().numpy()
        sf.write(output_path, enhanced_wav_np, 16000)

        print(f"增强结果已保存: {output_path}")
    else:
        print("没有找到测试音频")


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # 训练模型
    model, history = train_gtcrn()

    # 测试推理
    test_model_inference()

    print("\n完成! 你现在可以:")
    print("1. 查看训练曲线: ./logs/training_history_epoch_*.png")
    print("2. 使用最佳模型: ./checkpoints/best_model.pth")
    print("3. 修改配置重新训练以获得更好效果")
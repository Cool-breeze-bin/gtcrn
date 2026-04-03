import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import json
import soundfile as sf
import librosa
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# 从你的代码导入模型
from gtcrn import GTCRN  # 假设你的代码保存为gtcrn_model.py


class AudioDataset(Dataset):
    """音频数据集，支持实时数据增强"""

    def __init__(self, clean_dir, noisy_dir,
                 sample_rate=16000, n_fft=512, hop_length=256,
                 duration=4.0, max_samples=None, augment=True):
        super().__init__()

        self.clean_dir = Path(clean_dir)
        self.noisy_dir = Path(noisy_dir)
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.duration = duration
        self.segment_samples = int(duration * sample_rate)
        self.augment = augment

        # 获取文件列表
        self.clean_files = sorted(list(self.clean_dir.glob("*.wav")))
        if not self.clean_files:
            raise FileNotFoundError(f"在 {clean_dir} 中找不到.wav文件")

        # 匹配对应的带噪文件
        self.file_pairs = []
        for clean_file in self.clean_files:
            noisy_file = self.noisy_dir / clean_file.name
            if noisy_file.exists():
                self.file_pairs.append((clean_file, noisy_file))
            else:
                print(f"警告: 找不到对应的带噪文件 {clean_file.name}")

        if max_samples:
            self.file_pairs = self.file_pairs[:max_samples]

        print(f"加载了 {len(self.file_pairs)} 个音频对")

    def __len__(self):
        return len(self.file_pairs)

    def load_audio(self, audio_path):
        """加载并预处理音频"""
        try:
            audio, sr = sf.read(str(audio_path))

            # 转为单声道
            if len(audio.shape) > 1:
                audio = audio.mean(axis=1)

            # 重采样
            if sr != self.sample_rate:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)

            return audio
        except Exception as e:
            print(f"加载音频失败 {audio_path}: {e}")
            return np.zeros(self.segment_samples)

    def compute_stft(self, audio):
        """计算STFT"""
        if len(audio) < self.segment_samples:
            # 填充
            audio = np.pad(audio, (0, self.segment_samples - len(audio)))
        elif len(audio) > self.segment_samples:
            # 随机裁剪
            start = np.random.randint(0, len(audio) - self.segment_samples)
            audio = audio[start:start + self.segment_samples]

        # 转换为torch张量
        audio_tensor = torch.FloatTensor(audio).unsqueeze(0)  # [1, samples]

        # STFT
        window = torch.hann_window(self.n_fft)
        spec = torch.stft(
            audio_tensor,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=window,
            center=True,
            pad_mode='reflect',
            normalized=False,
            onesided=True,
            return_complex=True
        )

        return spec

    def __getitem__(self, idx):
        clean_path, noisy_path = self.file_pairs[idx]

        # 加载音频
        clean_audio = self.load_audio(clean_path)
        noisy_audio = self.load_audio(noisy_path)

        # 数据增强
        if self.augment:
            clean_audio, noisy_audio = self.data_augmentation(clean_audio, noisy_audio)

        # 计算STFT
        clean_spec = self.compute_stft(clean_audio)
        noisy_spec = self.compute_stft(noisy_audio)

        # 转换为模型输入格式 (F, T, 2)
        clean_spec = torch.view_as_real(clean_spec).squeeze(0)  # (F, T, 2)
        noisy_spec = torch.view_as_real(noisy_spec).squeeze(0)  # (F, T, 2)

        return {
            'clean_spec': clean_spec,  # (257, T, 2)
            'noisy_spec': noisy_spec,  # (257, T, 2)
            'clean_audio': torch.FloatTensor(clean_audio),
            'noisy_audio': torch.FloatTensor(noisy_audio),
            'clean_name': clean_path.stem,
            'noisy_name': noisy_path.stem
        }

    def data_augmentation(self, clean_audio, noisy_audio):
        """数据增强"""
        # 随机增益
        if np.random.random() < 0.3:
            gain = np.random.uniform(0.8, 1.2)
            clean_audio = clean_audio * gain
            noisy_audio = noisy_audio * gain

        # 随机相位反转
        if np.random.random() < 0.1:
            clean_audio = -clean_audio
            noisy_audio = -noisy_audio

        return clean_audio, noisy_audio


def complex_l1_loss(pred, target):
    """复数L1损失"""
    return torch.abs(pred - target).mean()


def magnitude_loss(pred, target):
    """幅度谱损失"""
    pred_mag = torch.abs(pred)
    target_mag = torch.abs(target)
    return F.l1_loss(pred_mag, target_mag)


def si_snr_loss(pred, target, eps=1e-8):
    """尺度不变信噪比损失"""
    # 归一化
    target = target - torch.mean(target, dim=-1, keepdim=True)
    pred = pred - torch.mean(pred, dim=-1, keepdim=True)

    # 计算尺度
    alpha = (target * pred).sum(dim=-1, keepdim=True) / \
            (pred * pred).sum(dim=-1, keepdim=True) + eps

    # 计算信号和噪声
    target_scaled = alpha * pred
    noise = target_scaled - target

    # 计算SI-SNR
    signal_power = (target_scaled ** 2).sum(dim=-1) + eps
    noise_power = (noise ** 2).sum(dim=-1) + eps

    si_snr = 10 * torch.log10(signal_power / noise_power)
    return -si_snr.mean()


class GTCRNLoss(nn.Module):
    """GTCRN复合损失函数"""

    def __init__(self, weights=None):
        super().__init__()
        self.weights = weights or {
            'spec_l1': 1.0,  # 频谱L1损失
            'mag_l1': 0.3,  # 幅度谱L1损失
            'si_snr': 0.2  # 时域SI-SNR损失
        }

    def forward(self, pred_spec, target_spec, pred_audio=None, target_audio=None):
        losses = {}

        # 频谱损失
        losses['spec_l1'] = complex_l1_loss(pred_spec, target_spec)

        # 幅度损失
        losses['mag_l1'] = magnitude_loss(pred_spec, target_spec)

        # 时域损失（如果提供）
        if pred_audio is not None and target_audio is not None:
            losses['si_snr'] = si_snr_loss(pred_audio, target_audio)
        else:
            losses['si_snr'] = torch.tensor(0.0, device=pred_spec.device)

        # 加权组合
        total_loss = sum(self.weights[k] * losses[k] for k in losses)

        return total_loss, losses


def train_epoch(model, dataloader, optimizer, criterion, device, epoch, config):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    loss_dict = {}

    progress_bar = tqdm(dataloader, desc=f'训练 Epoch {epoch}')
    for batch_idx, batch in enumerate(progress_bar):
        # 准备数据
        noisy_spec = batch['noisy_spec'].to(device)  # (B, 257, T, 2)
        clean_spec = batch['clean_spec'].to(device)  # (B, 257, T, 2)
        clean_audio = batch['clean_audio'].to(device)  # (B, samples)

        # 前向传播
        optimizer.zero_grad()
        enhanced_spec = model(noisy_spec)  # (B, 257, T, 2)

        # 计算时域波形（用于时域损失）
        window = torch.hann_window(config['n_fft']).to(device)
        enhanced_complex = torch.view_as_complex(enhanced_spec.contiguous())
        enhanced_audio = torch.istft(
            enhanced_complex,
            n_fft=config['n_fft'],
            hop_length=config['hop_length'],
            win_length=config['n_fft'],
            window=window,
            center=True,
            normalized=False,
            onesided=True,
            length=clean_audio.shape[-1]
        )

        # 计算损失
        loss, batch_losses = criterion(
            enhanced_spec, clean_spec, enhanced_audio, clean_audio
        )

        # 反向传播
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()

        # 累积损失
        total_loss += loss.item()
        for k, v in batch_losses.items():
            if k not in loss_dict:
                loss_dict[k] = 0
            loss_dict[k] += v.item()

        # 更新进度条
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'spec_l1': f'{batch_losses["spec_l1"].item():.4f}'
        })

    # 计算平均损失
    avg_loss = total_loss / len(dataloader)
    for k in loss_dict:
        loss_dict[k] /= len(dataloader)

    return avg_loss, loss_dict


def validate_epoch(model, dataloader, criterion, device, epoch, config):
    """验证一个epoch"""
    model.eval()
    total_loss = 0
    loss_dict = {}

    with torch.no_grad():
        progress_bar = tqdm(dataloader, desc=f'验证 Epoch {epoch}')
        for batch in progress_bar:
            noisy_spec = batch['noisy_spec'].to(device)
            clean_spec = batch['clean_spec'].to(device)
            clean_audio = batch['clean_audio'].to(device)

            # 前向传播
            enhanced_spec = model(noisy_spec)

            # 计算时域波形
            window = torch.hann_window(config['n_fft']).to(device)
            enhanced_complex = torch.view_as_complex(
                enhanced_spec.contiguous()
            )
            enhanced_audio = torch.istft(
                enhanced_complex,
                n_fft=config['n_fft'],
                hop_length=config['hop_length'],
                win_length=config['n_fft'],
                window=window,
                center=True,
                normalized=False,
                onesided=True,
                length=clean_audio.shape[-1]
            )

            # 计算损失
            loss, batch_losses = criterion(
                enhanced_spec, clean_spec, enhanced_audio, clean_audio
            )

            # 累积损失
            total_loss += loss.item()
            for k, v in batch_losses.items():
                if k not in loss_dict:
                    loss_dict[k] = 0
                loss_dict[k] += v.item()

            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'mag_l1': f'{batch_losses["mag_l1"].item():.4f}'
            })

    # 计算平均损失
    avg_loss = total_loss / len(dataloader)
    for k in loss_dict:
        loss_dict[k] /= len(dataloader)

    return avg_loss, loss_dict


def save_checkpoint(state, filename):
    """保存检查点为.tar格式"""
    torch.save(state, filename)
    print(f"检查点已保存: {filename}")


def main():
    # 训练配置
    config = {
        # 数据参数
        'sample_rate': 16000,
        'n_fft': 512,
        'hop_length': 256,
        'duration': 10,  # 音频片段长度（秒）

        # 训练参数
        'batch_size': 4,
        'epochs': 50,
        'learning_rate': 1e-2,
        'weight_decay': 1e-4,
        'gradient_clip': 5.0,
        # 'warmup_proportion': 5,
        # 'lr_decay': 0.95,
        # 损失权重
        'loss_weights': {
            'spec_l1': 1.0,
            'mag_l1': 0.5,
            'si_snr': 0.1
        },

        # 路径
        'train_clean_dir': './handledata/data/train/clean',
        'train_noisy_dir': './handledata/data/train/mix',
        'val_clean_dir': './data/val/clean',
        'val_noisy_dir': './data/val/noisy',
        'checkpoint_dir': './checkpoints',
        'log_dir': './logs',

        # 设备
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    }

    # 创建目录
    Path(config['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
    Path(config['log_dir']).mkdir(parents=True, exist_ok=True)

    # 保存配置
    with open(f"{config['checkpoint_dir']}/config.json", 'w') as f:
        json.dump(config, f, indent=2)

    print("=" * 60)
    print("GTCRN语音增强模型训练")
    print("=" * 60)
    print(f"使用设备: {config['device']}")
    print(f"配置:\n{json.dumps(config, indent=2)}")

    # 检查数据目录
    train_clean_files = list(Path(config['train_clean_dir']).glob("*.wav"))
    if not train_clean_files:
        print(f"错误: 训练目录中没有找到.wav文件: {config['train_clean_dir']}")
        print("请确保数据目录结构如下:")
        print("  data/train/clean/  # 干净语音")
        print("  data/train/noisy/  # 带噪语音")
        print("  data/val/clean/    # 验证集干净语音")
        print("  data/val/noisy/    # 验证集带噪语音")
        return

    # 创建数据集
    print("\n创建数据集...")
    train_dataset = AudioDataset(
        clean_dir=config['train_clean_dir'],
        noisy_dir=config['train_noisy_dir'],
        sample_rate=config['sample_rate'],
        n_fft=config['n_fft'],
        hop_length=config['hop_length'],
        duration=config['duration'],
        max_samples=100,  # 可选：限制样本数
        augment=True
    )

    val_dataset = AudioDataset(
        clean_dir=config['val_clean_dir'],
        noisy_dir=config['val_noisy_dir'],
        sample_rate=config['sample_rate'],
        n_fft=config['n_fft'],
        hop_length=config['hop_length'],
        duration=config['duration'],
        max_samples=20,
        augment=False
    )

    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0,  # Windows可能需要设为0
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
    model = GTCRN().to(device).eval()

    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型信息:")
    print(f"  总参数: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")

    # 优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )

    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        # verbose=True
    )

    # 损失函数
    criterion = GTCRNLoss(weights=config['loss_weights'])

    # 训练历史
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_losses': [],
        'val_losses': [],
        'learning_rate': []
    }

    best_val_loss = float('inf')
    best_epoch = 0

    # 训练循环
    print("\n开始训练...")
    for epoch in range(1, config['epochs'] + 1):
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch}/{config['epochs']}")
        print(f"{'=' * 60}")

        # 训练
        train_loss, train_losses = train_epoch(
            model, train_loader, optimizer, criterion, device, epoch, config
        )
        history['train_loss'].append(train_loss)
        history['train_losses'].append(train_losses)

        # 验证
        val_loss, val_losses = validate_epoch(
            model, val_loader, criterion, device, epoch, config
        )
        history['val_loss'].append(val_loss)
        history['val_losses'].append(val_losses)

        # 学习率调度
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        history['learning_rate'].append(current_lr)

        # 打印结果
        print(f"\nEpoch {epoch} 结果:")
        print(f"  训练损失: {train_loss:.6f}")
        for k, v in train_losses.items():
            print(f"    {k}: {v:.6f}")
        print(f"  验证损失: {val_loss:.6f}")
        for k, v in val_losses.items():
            print(f"    {k}: {v:.6f}")
        print(f"  学习率: {current_lr:.6f}")

        # 保存检查点
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_loss': train_loss,
            'val_loss': val_loss,
            'best_val_loss': best_val_loss,
            'config': config,
            'model_class': 'GTCRN',
            'model_args': {},
            'history': {k: v[:epoch] for k, v in history.items()}
        }

        checkpoint_path = f"{config['checkpoint_dir']}/checkpoint_epoch_{epoch:03d}.tar"
        save_checkpoint(checkpoint, checkpoint_path)

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_checkpoint = checkpoint.copy()
            best_checkpoint['is_best'] = True
            best_model_path = f"{config['checkpoint_dir']}/best_model.tar"
            save_checkpoint(best_checkpoint, best_model_path)
            print(f"  ✓ 新的最佳模型: {best_val_loss:.6f} (epoch {epoch})")

        # 每5个epoch保存一次训练历史
        if epoch % 5 == 0 or epoch == config['epochs']:
            history_path = f"{config['log_dir']}/history_epoch_{epoch}.json"
            with open(history_path, 'w') as f:
                json.dump(history, f, indent=2, default=lambda x: float(x) if isinstance(x, torch.Tensor) else x)

            # 绘制训练曲线
            plot_training_history(history, config['log_dir'], epoch)

    print(f"\n{'=' * 60}")
    print("训练完成!")
    print(f"最佳验证损失: {best_val_loss:.6f} (epoch {best_epoch})")
    print(f"模型保存在: {config['checkpoint_dir']}")
    print(f"日志保存在: {config['log_dir']}")
    print(f"{'=' * 60}")

    return model, history


def plot_training_history(history, log_dir, epoch):
    """绘制训练曲线"""
    try:
        import matplotlib.pyplot as plt

        plt.figure(figsize=(15, 5))

        # 损失曲线
        plt.subplot(1, 3, 1)
        plt.plot(history['train_loss'], 'b-', label='训练损失', linewidth=2)
        plt.plot(history['val_loss'], 'r-', label='验证损失', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('损失')
        plt.title('训练和验证损失')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 学习率曲线
        plt.subplot(1, 3, 2)
        plt.plot(history['learning_rate'], 'g-', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('学习率')
        plt.title('学习率变化')
        plt.yscale('log')
        plt.grid(True, alpha=0.3)

        # 各损失分量
        plt.subplot(1, 3, 3)
        if history['train_losses']:
            last_losses = history['train_losses'][-1]
            labels = list(last_losses.keys())
            values = list(last_losses.values())

            colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
            bars = plt.bar(range(len(labels)), values, color=colors)

            plt.xlabel('损失分量')
            plt.ylabel('损失值')
            plt.title(f'Epoch {epoch} 损失分量')
            plt.xticks(range(len(labels)), labels, rotation=45, ha='right')

            # 添加数值标签
            for bar, val in zip(bars, values):
                plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                         f'{val:.4f}', ha='center', va='bottom', fontsize=8)

        plt.tight_layout()
        plt.savefig(f"{log_dir}/training_history_epoch_{epoch:03d}.png",
                    dpi=150, bbox_inches='tight')
        plt.close()

        print(f"训练曲线已保存: {log_dir}/training_history_epoch_{epoch:03d}.png")
    except ImportError:
        print("警告: 未安装matplotlib，跳过绘图")
    except Exception as e:
        print(f"绘图失败: {e}")


if __name__ == "__main__":
    model, history = main()
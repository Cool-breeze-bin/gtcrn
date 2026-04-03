import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import soundfile as sf
import json
import argparse


class GTCRNInference:
    """GTCRN模型推理"""

    def __init__(self, checkpoint_path, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.checkpoint_path = Path(checkpoint_path)

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"检查点文件不存在: {checkpoint_path}")

        # 加载检查点
        self.checkpoint = torch.load(checkpoint_path, map_location='cpu')
        print(f"加载检查点: {checkpoint_path}")

        # 获取配置
        self.config = self.checkpoint.get('config', {})
        self.sample_rate = self.config.get('sample_rate', 16000)
        self.n_fft = self.config.get('n_fft', 512)
        self.hop_length = self.config.get('hop_length', 256)

        # 加载模型
        self.load_model()

        print(f"模型加载完成，设备: {self.device}")
        print(f"采样率: {self.sample_rate} Hz")
        print(f"FFT大小: {self.n_fft}")
        print(f"帧移: {self.hop_length}")

    def load_model(self):
        """加载GTCRN模型"""
        from gtcrn import GTCRN

        # 创建模型
        self.model = GTCRN().to(self.device)

        # 加载权重
        if 'model_state_dict' in self.checkpoint:
            self.model.load_state_dict(self.checkpoint['model_state_dict'])
        elif 'model' in self.checkpoint:
            self.model.load_state_dict(self.checkpoint['model'])
        else:
            raise KeyError("检查点中没有找到模型权重")

        self.model.eval()

    def enhance_audio(self, input_path, output_path=None, fix_freq=True):
        """
        增强音频文件

        Args:
            input_path: 输入音频路径
            output_path: 输出音频路径
            fix_freq: 是否修复频率维度
        """
        import librosa

        # 加载音频
        audio, sr = sf.read(input_path)

        # 转为单声道
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)

        # 重采样
        if sr != self.sample_rate:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)

        # 转换为张量
        audio_tensor = torch.FloatTensor(audio).unsqueeze(0).to(self.device)

        # 计算STFT
        window = torch.hann_window(self.n_fft).to(self.device)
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

        # 转换为模型输入格式
        spec_real = torch.view_as_real(spec)  # [1, 257, T, 2]

        # 推理
        with torch.no_grad():
            enhanced_spec = self.model(spec_real)  # [1, F_out, T, 2]

        B, F_out, T, C = enhanced_spec.shape

        # 修复频率维度
        expected_freq = 257
        if fix_freq and F_out != expected_freq:
            print(f"修复频率维度: {F_out} -> {expected_freq}")
            enhanced_spec = enhanced_spec.permute(0, 3, 1, 2)
            enhanced_spec = F.interpolate(
                enhanced_spec,
                size=(expected_freq, T),
                mode='bilinear',
                align_corners=False
            )
            enhanced_spec = enhanced_spec.permute(0, 2, 3, 1)

        # 转换格式
        enhanced_spec = enhanced_spec.permute(0, 3, 2, 1)  # [1, 2, T, 257]
        try:
            enhanced_complex = torch.view_as_complex(enhanced_spec.contiguous())
            print(f"复数形状: {enhanced_complex.shape}")
        except Exception as e:
            print(f"转换为复数失败: {e}")
            print("尝试其他维度排列...")

            # 尝试其他排列
            for perm in [(0, 3, 2, 1), (0, 2, 3, 1), (0, 3, 1, 2)]:
                try:
                    test_spec = enhanced_spec.permute(*perm)
                    if test_spec.shape[-1] == 2:
                        enhanced_complex = torch.view_as_complex(test_spec.contiguous())
                        print(f"使用排列 {perm}: 成功")
                        break
                except:
                    continue
            else:
                print("所有排列都失败")
                return None

        # enhanced_complex = torch.view_as_complex(enhanced_spec.contiguous())

        # ISTFT
        enhanced_wav = torch.istft(
            enhanced_complex,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.n_fft,
            window=window,
            center=True,
            normalized=False,
            onesided=True,
            length=audio_tensor.shape[-1],
            return_complex=False
        )

        # 保存结果
        enhanced_audio = enhanced_wav.squeeze().cpu().numpy()

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, enhanced_audio, self.sample_rate)
            print(f"增强结果保存到: {output_path}")

        return enhanced_audio

    def batch_enhance(self, input_dir, output_dir, file_pattern='*.wav'):
        """批量增强音频"""
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        audio_files = list(input_dir.glob(file_pattern))
        if not audio_files:
            print(f"在 {input_dir} 中没有找到 {file_pattern} 文件")
            return []

        results = []
        for audio_file in audio_files:
            try:
                output_file = output_dir / f"enhanced_{audio_file.name}"
                enhanced = self.enhance_audio(
                    str(audio_file),
                    str(output_file)
                )
                results.append((str(audio_file), str(output_file)))
                print(f"完成: {audio_file.name}")
            except Exception as e:
                print(f"处理失败 {audio_file}: {e}")

        return results


def main():
    parser = argparse.ArgumentParser(description='GTCRN语音增强推理')
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/best_model.tar',
                        help='模型检查点路径 (.tar)')
    parser.add_argument('--input', type=str, required=True,
                        help='输入音频文件或目录')
    parser.add_argument('--output', type=str, default=None,
                        help='输出音频文件或目录')
    parser.add_argument('--batch', action='store_true',
                        help='批量处理模式（当input是目录时）')
    parser.add_argument('--device', type=str, default='cuda',
                        choices=['cuda', 'cpu'],
                        help='运行设备')

    args = parser.parse_args()

    # 初始化推理器
    enhancer = GTCRNInference(args.checkpoint, args.device)

    if args.batch or Path(args.input).is_dir():
        # 批量处理
        if args.output is None:
            args.output = './enhanced_results'

        results = enhancer.batch_enhance(
            input_dir=args.input,
            output_dir=args.output
        )

        print(f"\n批量处理完成!")
        print(f"处理了 {len(results)} 个文件")
        print(f"结果保存在: {args.output}")
    else:
        # 单个文件处理
        if args.output is None:
            args.output = f"./enhanced_{Path(args.input).name}"

        enhanced = enhancer.enhance_audio(
            input_path=args.input,
            output_path=args.output
        )

        print(f"\n处理完成!")
        print(f"输入: {args.input}")
        print(f"输出: {args.output}")


if __name__ == "__main__":
    main()
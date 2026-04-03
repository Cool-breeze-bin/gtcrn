import librosa
import numpy as np
import matplotlib.pyplot as plt

# 加载音频文件
audio_path = '男A-NMAX155喇叭.wav'
y, sr = librosa.load(audio_path, sr=None)  # sr=None保持原始采样率

fig, ax = plt.subplots(nrows=4,sharex=True)
librosa.display.waveshow(y,sr=sr,ax=ax[0])
ax[0].set(title='Envelope view, mono')
ax[0].label_outer()

# 计算梅尔频谱图
S = librosa.feature.melspectrogram(y=y, sr=sr)

log_S = librosa.power_to_db(S, ref=np.max)
librosa.display.specshow(log_S, x_axis='time', y_axis='mel', sr=sr,ax=ax[1])
ax[1].set(title='Mel spectrogram')
ax[1].label_outer()

stft = librosa.stft(y) # 短时傅里叶变换频谱图
log_stft = librosa.amplitude_to_db(abs(stft), ref=np.max)
librosa.display.specshow(log_stft, x_axis='time', y_axis='mel', sr=sr,ax=ax[2])
ax[2].set(title='STFT')
ax[2].label_outer()

y_harm, y_perc = librosa.effects.hpss(y)
librosa.display.waveshow(y_harm, sr=sr, alpha=1, ax=ax[3], label='Harmonic') # 谐波
librosa.display.waveshow(y_perc, sr=sr, color='r', alpha=0.5, ax=ax[3], label='Percussive')
ax[3].set(title='Multiple waveforms')
ax[3].legend()

# 绘制转置波和自相似矩阵
fig, ax = plt.subplot_mosaic("hSSS;hSSS;hSSS;.vvv")
y, sr = librosa.load(audio_path)
chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
sim = librosa.segment.recurrence_matrix(chroma, mode='affinity')
librosa.display.specshow(sim, ax=ax['S'], sr=sr,
                         x_axis='time', y_axis='time',
                         auto_aspect=False)
ax['S'].label_outer()
ax['S'].sharex(ax['v'])
ax['S'].sharey(ax['h'])
ax['S'].set(title='Self-similarity')
librosa.display.waveshow(y, ax=ax['v'])
ax['v'].label_outer()
ax['v'].set(title='transpose=False')
librosa.display.waveshow(y, ax=ax['h'], transpose=True)
ax['h'].label_outer()
ax['h'].set(title='transpose=True')

# fig, (ax, ax2) = plt.subplots(nrows=2, sharex=True)
# ax.set(xlim=[0.75, 0.78], title='Sample view', ylim=[-0.2, 0.2])
# librosa.display.waveshow(y, sr=sr, ax=ax, marker='.', label='Full signal')
# librosa.display.waveshow(y_harm, sr=sr, alpha=0.5, ax=ax2, label='Harmonic')
# librosa.display.waveshow(y_perc, sr=sr, color='r', alpha=0.5, ax=ax2, label='Percussive')
# ax.label_outer()
# ax.legend()
# ax2.legend()

# ax.legend()
# 可视化
# plt.figure(figsize=(10, 4))
# # librosa.display.specshow(log_S, x_axis='time', y_axis='mel', sr=sr)
# librosa.display.specshow(log_stft, x_axis='time', y_axis='mel', sr=sr)
# plt.colorbar(format='%+2.0f dB')
# # plt.title('Mel-frequency spectrogram')
# plt.title('MAnA-NMAX155Audio')
plt.tight_layout()
plt.show()

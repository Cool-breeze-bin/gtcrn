import os
import librosa
import numpy as np
import soundfile as sf

def mixed_audio(clean,noise,clean_sr,noise_sr):
    if clean_sr != noise_sr:
        noise = librosa.resample(noise, orig_sr=noise_sr, target_sr=clean_sr)
    min_len = min(len(clean), len(noise))
    mix_audio = clean[:min_len] + noise[:min_len]
    return mix_audio
    # sf.write(os.path.join('test_wavs', 'enh_man_A_test_mixed.wav'), mixed_audio, sr_clean)

def get_clean_audios():
    files = []
    f_ends = []
    clean_path = './data/train/clean'
    clean_files = os.listdir(clean_path)
    for f in clean_files:
        if f.endswith('.wav'):
            f_ends.append(f)
            # files.append(os.path.join(clean_path, f))
    return f_ends

def get_noise_audios():
    files = []
    f_ends = []
    noise_path = './data/train/noise'
    noise_files = os.listdir(noise_path)
    for f in noise_files:
        if f.endswith('.wav'):
            f_ends.append(f)
            # files.append(os.path.join(noise_path, f))
    return f_ends

def main():
    clean_path_dir = './data/train/clean/'
    noise_path_dir = './data/train/noise/'
    mix_path_dir = './data/train/mix/'
    clean_paths = get_clean_audios()
    noise_paths = get_noise_audios()
    i = 0
    j = 1
    for clean_path in clean_paths:
        clean_y,clean_sr = librosa.load(clean_path_dir+clean_path,sr=None)
        for noise_path in noise_paths:
            noise_y,noise_sr = librosa.load(noise_path_dir+noise_path,sr=None)
            mix_y = mixed_audio(clean_y,noise_y,clean_sr,noise_sr)
            sf.write(os.path.join(mix_path_dir, clean_path), mix_y, clean_sr)
    # print(clean_paths)

if __name__ == '__main__':
    main()
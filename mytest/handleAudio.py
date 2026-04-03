import torch
# from gtcrn.infer import enhance_audio

# 加载模型（以DNS3场景为例）
model = torch.load('checkpoints/model_trained_on_dns3.tar')

# 处理音频文件（输入输出均为WAV格式）
enhanced_audio = enhance_audio('男A-NMAX155喇叭.wav', model)
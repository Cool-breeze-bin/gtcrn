import os

import librosa
import torch
import soundfile as sf
from gtcrn import GTCRN


## load model
device = torch.device("cpu")
model = GTCRN().eval()
ckpt = torch.load(os.path.join('checkpoints', 'model_trained_on_dns3.tar'), map_location=device)
model.load_state_dict(ckpt['model'])

## load data
mix, fs = sf.read(os.path.join('mytest', 'ManA_speed_speaker.wav'), dtype='float32')
assert fs == 16000

## inference
input = torch.stft(torch.from_numpy(mix), 512, 256, 512, torch.hann_window(512).pow(0.5), return_complex=True)
print(input.shape)
input = torch.view_as_real(input)
with torch.no_grad():
    output = model(input[None])[0]
    print(output.shape)
    output = output.contiguous()
    output = torch.view_as_complex(output)
    print(output.shape)
enh = torch.istft(output, 512, 256, 512, torch.hann_window(512).pow(0.5), return_complex=False)
# librosa.istft()
## save enhanced wav
sf.write(os.path.join('test_wavs', 'enh_man_A_2_speed——.wav'), enh.detach().cpu().numpy(), fs)

from gtcrn import GTCRN
from torch.utils.data import Dataset, DataLoader
import librosa

class AudioDataset(Dataset):
    def __init__(self,clean_paths,noise_paths):
        self.clean_paths = clean_paths
        self.noise_paths = noise_paths
    def __getitem__(self, idx):
        clean, _ = librosa.load(self.clean_paths[idx], sr=16000)
        noise, _ = librosa.load(self.noise_paths[idx], sr=16000)

        clean_spec = librosa.stft(clean).T
        noise_spec = librosa.stft(noise).T
        mixed_spec = clean_spec + noise_spec * 0.1
        return clean_spec,mixed_spec


def main():
    dataset = AudioDataset(clean_paths='',noise_paths='')
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    model = GTCRN().eval()
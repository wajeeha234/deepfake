import os
import torch
import librosa
import numpy as np
import random
from torch.utils.data import Dataset

# Data Augmentation Function
def augment_audio(signal, sr):
    # Add Gaussian noise
    if random.random() < 0.3:
        noise = np.random.randn(len(signal)) * 0.005
        signal = signal + noise

    # Pitch shift (safe to use)
    if random.random() < 0.3:
        steps = random.choice([-2, -1, 1, 2])
        try:
            signal = librosa.effects.pitch_shift(signal, sr=sr, n_steps=steps)
        except Exception:
            pass  # Fallback to original signal if pitch_shift fails

    # ⚠️ Removed time stretching — it causes shape errors with short clips

    return signal

class AudioDataset(Dataset):
    def __init__(self, sr=16000, duration=3):
        self.data = []
        self.labels = []
        self.sr = sr
        self.duration = duration
        self.fixed_length = sr * duration
        self.root_dir = 'data/for-norm/testing'  # <- You can change to full dataset path if needed

        for label, folder in enumerate(['real', 'fake']):
            folder_path = os.path.join(self.root_dir, folder)
            for file in os.listdir(folder_path):
                if file.endswith('.wav'):
                    self.data.append(os.path.join(folder_path, file))
                    self.labels.append(label)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        file_path = self.data[idx]
        label = self.labels[idx]

        # Load and resample
        signal, _ = librosa.load(file_path, sr=self.sr)

        # Fix length
        if len(signal) < self.fixed_length:
            pad_width = self.fixed_length - len(signal)
            signal = np.pad(signal, (0, pad_width))
        else:
            signal = signal[:self.fixed_length]

        # Data Augmentation
        signal = augment_audio(signal, self.sr)

        # Convert to Mel Spectrogram
        mel_spec = librosa.feature.melspectrogram(y=signal, sr=self.sr, n_mels=64)
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

        # Convert to torch tensor
        mel_spec_db = torch.tensor(mel_spec_db, dtype=torch.float32).unsqueeze(0)
        label = torch.tensor(label, dtype=torch.long)

        return mel_spec_db, label

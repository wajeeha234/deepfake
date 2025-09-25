
import torch
import librosa
import numpy as np
from train_model import DeepSonarCNN  # Import your trained model from train_model.py

# Load the trained model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = DeepSonarCNN().to(device)
model.load_state_dict(torch.load('models/deep_sonar_model.pth'))
model.eval()

# Preprocess the unseen audio
def preprocess_audio(file_path, sr=16000, duration=3):
    signal, _ = librosa.load(file_path, sr=sr)

    # Pad or cut to fixed length
    fixed_length = sr * duration
    if len(signal) < fixed_length:
        pad_width = fixed_length - len(signal)
        signal = np.pad(signal, (0, pad_width))
    else:
        signal = signal[:fixed_length]

    # Convert to Mel Spectrogram
    mel_spec = librosa.feature.melspectrogram(y=signal, sr=sr, n_mels=64)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    mel_spec_db = torch.tensor(mel_spec_db).unsqueeze(0).unsqueeze(0)  # Add batch and channel dimensions
    return mel_spec_db.to(device)

# Function to make prediction
def predict(file_path):
    mel_spec_db = preprocess_audio(file_path)

    # Make prediction
    with torch.no_grad():
        output = model(mel_spec_db)
        prediction = (output > 0.5).int()  # Threshold the output
        label = 'real' if prediction.item() == 0 else 'fake'
        return label

# Example usage with an unseen audio file
if __name__ == '__main__':
    unseen_audio_path = 'D:\\6thSem\\IS\\project\\w.wav'  # Replace with your unseen audio file path
    prediction = predict(unseen_audio_path)
    print(f"The predicted label for the audio is: {prediction}")

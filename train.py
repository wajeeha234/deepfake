import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from utills2 import AudioDataset
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from utills import AudioDataset
import matplotlib.pyplot as plt

# DeepSonar-like CNN model
class DeepSonarCNN(nn.Module):
    def __init__(self):
        super(DeepSonarCNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.cnn(x)
        x = self.classifier(x)
        return x

if __name__ == "__main__":
    batch_size = 16
    learning_rate = 0.001
    epochs = 10

    dataset = AudioDataset()
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, num_workers=0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DeepSonarCNN().to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    train_losses, val_losses = [], []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X, y in train_loader:
            X, y = X.to(device), y.float().to(device).unsqueeze(1)
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        train_losses.append(total_loss / len(train_loader))

        # Validation phase
        model.eval()
        val_loss = 0
        correct = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.float().to(device).unsqueeze(1)
                outputs = model(X)
                val_loss += criterion(outputs, y).item()
                preds = (outputs > 0.5).int()
                correct += (preds == y.int()).sum().item()

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        val_losses.append(val_loss / len(val_loader))
        accuracy = correct / len(val_set)

        # Compute evaluation metrics
        try:
            precision = precision_score(all_labels, all_preds, zero_division=0)
            recall = recall_score(all_labels, all_preds, zero_division=0)
            f1 = f1_score(all_labels, all_preds, zero_division=0)
            roc = roc_auc_score(all_labels, all_preds)
        except:
            precision = recall = f1 = roc = 0.0

        print(f"Epoch {epoch+1}: Train Loss={train_losses[-1]:.4f}, Val Loss={val_losses[-1]:.4f}, "
              f"Accuracy={accuracy:.4f}, Precision={precision:.4f}, Recall={recall:.4f}, "
              f"F1={f1:.4f}, ROC-AUC={roc:.4f}")

    # Save model
    os.makedirs('model1', exist_ok=True)
    torch.save(model.state_dict(), 'model1/deep_sonar_model.pth')

    # Plotting the losses
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training vs Validation Loss')
    plt.legend()
    plt.tight_layout()
    plt.show()

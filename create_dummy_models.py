import torch
import torch.nn as nn
from pathlib import Path

BASE = Path(r"C:\Users\BALU\OneDrive\Desktop\dipression detection")

# 1. Autoencoder
class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(262, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(32, 64), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 262)
        )
        self.classifier = nn.Sequential(
            nn.Linear(32, 16), nn.ReLU(),
            nn.Linear(16, 1)
        )
    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), self.classifier(z), z

torch.save(Autoencoder().state_dict(), BASE / "results_autoencoder" / "best_model.pth")
print("[OK] Autoencoder model saved")

# 2. GAN - save generator, discriminator, and classifier
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(100, 256), nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
            nn.Linear(256, 512), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
            nn.Linear(512, 262), nn.Tanh()
        )
    def forward(self, z): return self.model(z)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(262, 512), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(256, 1), nn.Sigmoid()
        )
    def forward(self, x): return self.model(x)

class GANClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(262, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 1)
        )
    def forward(self, x): return self.model(x)

torch.save({
    'generator': Generator().state_dict(),
    'discriminator': Discriminator().state_dict(),
    'classifier': GANClassifier().state_dict()
}, BASE / "results_gan" / "best_model.pth")
print("[OK] GAN model saved")

# 3. Transformer
class TransformerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokenizer = nn.Linear(33, 32)  # 262/8 = ~33
        self.cls_token = nn.Parameter(torch.randn(1, 1, 32))
        self.pos_embedding = nn.Parameter(torch.randn(1, 9, 32))
        encoder_layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, dim_feedforward=128, dropout=0.3, activation='gelu', batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)
        self.classifier = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 64), nn.GELU(), nn.Dropout(0.3), nn.Linear(64, 1))
    def forward(self, x):
        B = x.shape[0]
        tokens = x.view(B, 8, -1)[:, :, :33]
        tokens = self.tokenizer(tokens)
        cls = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        tokens = tokens + self.pos_embedding
        out = self.transformer(tokens)
        return self.classifier(out[:, 0])

torch.save(TransformerModel().state_dict(), BASE / "results_transformer" / "best_model.pth")
print("[OK] Transformer model saved")

# 4. Transfer Learning
class TransferModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Sequential(nn.Linear(262, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.4))
        self.layer2 = nn.Sequential(nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3))
        self.layer3 = nn.Sequential(nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3))
        self.layer4 = nn.Sequential(nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2))
        self.classifier = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))
    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.classifier(x)

torch.save(TransferModel().state_dict(), BASE / "results_transfer_learning" / "best_model.pth")
print("[OK] Transfer Learning model saved")

# 5. LSTM
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=10, hidden_size=64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        self.attention = nn.Sequential(nn.Linear(128, 64), nn.Tanh(), nn.Linear(64, 1))
        self.classifier = nn.Sequential(nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))
    def forward(self, x):
        x = x.view(-1, 26, 10)
        out, _ = self.lstm(x)
        attn = torch.softmax(self.attention(out), dim=1)
        context = torch.sum(attn * out, dim=1)
        return self.classifier(context)

torch.save(LSTMModel().state_dict(), BASE / "results_lstm" / "best_model.pth")
print("[OK] LSTM model saved")

print("\nAll 5 dummy model files created!")

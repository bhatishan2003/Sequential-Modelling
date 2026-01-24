import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# -------------------------------
# Dataset
# -------------------------------
class TempDataset(Dataset):
    def __init__(self, data, seq_len):
        self.data = data
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        x = self.data[idx:idx+self.seq_len]
        y = self.data[idx+self.seq_len]
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )

# -------------------------------
# Models
# -------------------------------
class RNNModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=50):
        super().__init__()
        self.rnn = nn.RNNCell(input_size, hidden_size)
        self.fc = nn.Linear(hidden_size, 1)
        self.hidden_size = hidden_size

    def forward(self, x):
        batch_size, sequence_length, _ = x.shape
        hx = torch.zeros(batch_size, self.hidden_size)
        for i in range(sequence_length):
            hx = self.rnn(x[:,i,:], hx)
        return self.fc(hx)

class LinearSeqModel(nn.Module):
    def __init__(self, seq_len, hidden_size=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(seq_len, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        x = x.squeeze(-1)
        return self.net(x)

# -------------------------------
# Train / Eval
# -------------------------------
def train(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        preds = model(x)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
    return total_loss / len(loader)

def evaluate(model, loader, device):
    model.eval()
    preds_all, targets_all = [], []

    with torch.no_grad():
        for x, y in loader:
            preds = model(x.to(device)).cpu().numpy()
            preds_all.append(preds)
            targets_all.append(y.numpy())

    return mean_squared_error(
        np.vstack(targets_all),
        np.vstack(preds_all),
    )

# -------------------------------
# Main
# -------------------------------
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load data
    df = pd.read_csv(args.csv_path)
    temps = df["Temperature"].values.reshape(-1, 1)

    scaler = MinMaxScaler()
    temps = scaler.fit_transform(temps)

    split = int(len(temps) * 0.8)
    train_data = temps[:split]
    test_data = temps[split - args.seq_len :]

    train_ds = TempDataset(train_data, args.seq_len)
    test_ds = TempDataset(test_data, args.seq_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    models = {
        "RNN": RNNModel(hidden_size=args.hidden_size),
        "Linear": LinearSeqModel(seq_len=args.seq_len, hidden_size=args.hidden_size),
    }

    # -------------------------------
    # Training
    # -------------------------------   
    epoch_losses = {}
    test_results = {}

    for name, model in models.items():
        print(f"\nTraining {name} model")
        model.to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        criterion = nn.MSELoss()

        losses = []
        test_mse = []
        for epoch in range(args.epochs):
            loss = train(model, train_loader, optimizer, criterion, device)
            losses.append(loss)
            print(f"{name} | Epoch [{epoch+1}/{args.epochs}] Loss: {loss:.6f}")

            test_mse.append(evaluate(model, test_loader, device))

        epoch_losses[name] = losses
        test_results[name] = test_mse

    # -------------------------------
    # Plot comparison
    # -------------------------------
    for category_name, category_data in [("Train", epoch_losses),("Test", test_results)]:
        plt.figure(figsize=(8, 5))
        plt.plot(category_data["RNN"], label="RNN")
        plt.plot(category_data["Linear"], label="Linear (MLP)")
        plt.xlabel("Epoch")
        plt.ylabel("MSE Loss")
        plt.title(category_name + " Loss Comparison")
        plt.legend()
        plt.grid(True)
        plt.savefig(category_name.lower() + "_loss_comparison.png")
        plt.close()


# -------------------------------
# Argparse
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", type=str, default="daily-max-temperatures.csv")
    parser.add_argument("--seq_len", type=int, default=30)
    parser.add_argument("--hidden_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.001)

    args = parser.parse_args()
    main(args)

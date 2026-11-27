"""LSTM building blocks ported from the earlier hybrid model (jbi-cancer-forecast).

Change from the original: the validation split is chronological (last 20% of
windows) instead of a random split.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class ResidualLSTM(nn.Module):
    def __init__(self, input_size: int = 1, hidden: int = 64, layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, num_layers=layers, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])


def make_residual_windows(residual_series: np.ndarray, lookback: int = 12):
    """Windows (n-lookback, lookback, 1) and targets (n-lookback, 1)."""
    arr = np.asarray(residual_series, dtype="float32").reshape(-1, 1)
    if lookback >= len(arr):
        raise ValueError(f"Lookback ({lookback}) must be smaller than series length ({len(arr)})")
    xs = [arr[i - lookback:i] for i in range(lookback, len(arr))]
    ys = [arr[i] for i in range(lookback, len(arr))]
    return np.stack(xs), np.stack(ys)


def train_lstm(model, train_loader, val_loader, epochs, lr, device="cpu", patience=8):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    best, wait, best_state = float("inf"), 0, None
    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                tot += loss_fn(model(xb), yb).item() * len(xb)
                n += len(xb)
        val = tot / max(1, n)
        if val < best:
            best, wait = val, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return model


def train_residual_lstm(X: np.ndarray, Y: np.ndarray, hidden: int = 32, epochs: int = 50,
                        lr: float = 1e-3, patience: int = 8, seed: int = 42) -> ResidualLSTM:
    """Chronological split: first 80% of windows train, last 20% validate (>=1 each)."""
    n = len(X)
    if n < 2:
        raise ValueError("need at least 2 residual windows")
    ntr = min(max(1, int(n * 0.8)), n - 1)
    Xt, Yt = torch.tensor(X), torch.tensor(Y)
    train_ds = TensorDataset(Xt[:ntr], Yt[:ntr])
    val_ds = TensorDataset(Xt[ntr:], Yt[ntr:])
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    tl = DataLoader(train_ds, batch_size=32, shuffle=True, generator=gen)
    vl = DataLoader(val_ds, batch_size=32, shuffle=False)
    model = ResidualLSTM(hidden=hidden)
    return train_lstm(model, tl, vl, epochs=epochs, lr=lr, device="cpu", patience=patience)

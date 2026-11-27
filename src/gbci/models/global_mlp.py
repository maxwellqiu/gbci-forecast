"""Small PyTorch MLP trained across all countries, with pooled split-conformal intervals."""
import numpy as np
import pandas as pd
import torch
from torch import nn

from gbci.backtest import FORECAST_COLS
from gbci.config import LEVELS, SEED
from gbci.models.conformal import global_conformal

CHUNK = 10


def _mlp_point(train: pd.DataFrame, h: int, window: int = 5, hidden: int = 32,
               epochs: int = 200, seed: int = SEED) -> pd.DataFrame:
    """Point forecast only: columns unique_id, ds, y_hat."""
    df = train[["unique_id", "ds", "y"]].copy()
    df["unique_id"] = df["unique_id"].astype(str)
    df["ds"] = df["ds"].astype(int)
    df = df.sort_values(["unique_id", "ds"])
    series = {u: g for u, g in df.groupby("unique_id", sort=True)}

    xs, ys = [], []
    for g in series.values():
        d = np.diff(g["y"].to_numpy(float))
        for t in range(window, len(d) - CHUNK + 1):
            xs.append(d[t - window:t])
            ys.append(d[t:t + CHUNK])
    if not xs:
        raise ValueError(f"no series long enough for MLP training (need > {window + CHUNK} diffs)")
    X, Y = np.asarray(xs), np.asarray(ys)
    xm, xsd = X.mean(), X.std() or 1.0
    ym, ysd = Y.mean(), Y.std() or 1.0

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(window, hidden), nn.ReLU(),
                            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, CHUNK))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        xt = torch.tensor((X - xm) / xsd, dtype=torch.float32)
        yt = torch.tensor((Y - ym) / ysd, dtype=torch.float32)
        for _ in range(epochs):
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(xt), yt)
            loss.backward()
            opt.step()

        rows = []
        net.eval()
        with torch.no_grad():
            for u, g in series.items():
                y = g["y"].to_numpy(float)
                if len(y) < window + 1:
                    continue
                hist = list(np.diff(y))
                pred = []
                while len(pred) < h:
                    w = np.asarray(hist[-window:])
                    inp = torch.tensor(((w - xm) / xsd)[None, :], dtype=torch.float32)
                    out = net(inp).numpy()[0] * ysd + ym
                    pred.extend(out.tolist())
                    hist.extend(out.tolist())
                lvl = y[-1] + np.cumsum(pred[:h])
                last = int(g["ds"].iloc[-1])
                rows.append(pd.DataFrame({"unique_id": u, "ds": last + 1 + np.arange(h),
                                          "y_hat": lvl}))
    finally:
        torch.set_num_threads(prev_threads)
    out = pd.concat(rows, ignore_index=True)
    out["ds"] = out["ds"].astype(int)
    return out


def forecast_mlp(train: pd.DataFrame, h: int, window: int = 5, hidden: int = 32,
                 epochs: int = 200, seed: int = SEED, levels=LEVELS,
                 h_cal: int = 10, min_fit: int = 15) -> pd.DataFrame:
    def point(t, k):
        return _mlp_point(t, k, window, hidden, epochs, seed)

    qs = global_conformal(train, h, point, levels=levels, h_cal=h_cal, min_fit=min_fit)
    f = point(train, h)
    f["model"] = "mlp"
    f = f.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    step = f.groupby("unique_id").cumcount().to_numpy()
    for lv in levels:
        q = qs[lv][step]
        f[f"lo{lv}"] = f["y_hat"] - q
        f[f"hi{lv}"] = f["y_hat"] + q
    return f[FORECAST_COLS]

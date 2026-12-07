"""Historical-analogue Gaussian band (uncalibrated baseline): k nearest training windows, diagonal Gaussian in the heading frame."""
import numpy as np

from .predictor import from_frame


def _features(hist, w_pos_km=1.0, w_head=2.0, w_speed=0.5):
    x, y, sog, cog = hist[:, -1, 0], hist[:, -1, 1], hist[:, -1, 2], hist[:, -1, 3]
    return np.stack([w_pos_km * x / 1000.0, w_pos_km * y / 1000.0, w_head * np.sin(cog), w_head * np.cos(cog),
                     w_speed * sog], -1).astype(np.float32)


def _disp_frame(hist, fut):
    x0, y0, h0 = hist[:, -1, 0:1], hist[:, -1, 1:2], hist[:, -1, 3:4]
    dx, dy = fut[..., 0] - x0, fut[..., 1] - y0
    return np.stack([dx * np.sin(h0) + dy * np.cos(h0), dx * np.cos(h0) - dy * np.sin(h0)], -1)


class AnalogueBand:
    def __init__(self, k=50, device=None):
        import torch
        self.torch, self.k = torch, k
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, hist, fut):
        torch = self.torch
        self.F = fut.shape[1]
        self.Xf = torch.tensor(_features(hist), device=self.device)
        self.D = torch.tensor(_disp_frame(hist, fut), dtype=torch.float32, device=self.device)
        return self

    def predict_dist(self, hist, chunk=2048):
        torch = self.torch
        Q = torch.tensor(_features(hist), device=self.device)
        ms, ss = [], []
        with torch.no_grad():
            for i in range(0, len(Q), chunk):
                idx = torch.cdist(Q[i:i + chunk], self.Xf).topk(self.k, largest=False).indices
                nb = self.D[idx]
                ms.append(nb.mean(1).cpu().numpy())
                ss.append(nb.std(1).clamp_min(1.0).cpu().numpy())
        m, s = np.concatenate(ms), np.concatenate(ss)
        return from_frame(m, hist), s

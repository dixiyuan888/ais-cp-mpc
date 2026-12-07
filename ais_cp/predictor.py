"""Trajectory predictors in the target's heading frame: constant velocity, LSTM, Gaussian LSTM (with MC dropout)
and Gaussian Transformer.
"""
import numpy as np


def to_frame(hist):
    x0, y0, h0 = hist[:, -1, 0:1], hist[:, -1, 1:2], hist[:, -1, 3:4]
    dx, dy = hist[..., 0] - x0, hist[..., 1] - y0
    along = dx * np.sin(h0) + dy * np.cos(h0)
    cross = dx * np.cos(h0) - dy * np.sin(h0)
    dcog = np.angle(np.exp(1j * (hist[..., 3] - h0)))
    return np.stack([along, cross, hist[..., 2], dcog], axis=-1)


def from_frame(out, hist):
    x0, y0, h0 = hist[:, -1, 0:1], hist[:, -1, 1:2], hist[:, -1, 3:4]
    a, c = out[..., 0], out[..., 1]
    x = x0 + a * np.sin(h0) + c * np.cos(h0)
    y = y0 + a * np.cos(h0) - c * np.sin(h0)
    return np.stack([x, y], axis=-1)


class ConstantVelocity:

    def __init__(self, step_s):
        self.step_s = step_s

    def fit(self, *_):
        return self

    def predict(self, hist, F):
        x0, y0, s, c = (hist[:, -1, k:k + 1] for k in range(4))
        tau = np.arange(1, F + 1)[None, :] * self.step_s
        return np.stack([x0 + s * np.sin(c) * tau, y0 + s * np.cos(c) * tau], axis=-1)


class LSTMPredictor:

    def __init__(self, F, hidden=128, layers=2, epochs=30, lr=1e-3, batch=256, device=None, seed=0):
        import torch
        self.torch, self.F = torch, F
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        nn = torch.nn

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.lstm = nn.LSTM(4, hidden, layers, batch_first=True)
                s.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, F * 2))

            def forward(s, z):
                h, _ = s.lstm(z)
                return s.head(h[:, -1]).view(-1, F, 2)

        self.net = Net().to(self.device)
        self.epochs, self.lr, self.batch = epochs, lr, batch
        self.mu = self.sd = None
        self.history = []

    def _target(self, hist, fut):
        x0, y0, h0 = hist[:, -1, 0:1], hist[:, -1, 1:2], hist[:, -1, 3:4]
        dx, dy = fut[..., 0] - x0, fut[..., 1] - y0
        return np.stack([dx * np.sin(h0) + dy * np.cos(h0), dx * np.cos(h0) - dy * np.sin(h0)], axis=-1)

    def fit(self, hist, fut, val=None):
        torch = self.torch
        Z = to_frame(hist)
        self.mu, self.sd = Z.reshape(-1, 4).mean(0), Z.reshape(-1, 4).std(0) + 1e-6
        Zt = torch.tensor((Z - self.mu) / self.sd, dtype=torch.float32, device=self.device)
        Yt = torch.tensor(self._target(hist, fut) / 1000.0, dtype=torch.float32, device=self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        n = len(Zt)
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(n, device=self.device)
            tot = 0.0
            for i in range(0, n, self.batch):
                b = perm[i:i + self.batch]
                loss = torch.linalg.vector_norm(self.net(Zt[b]) - Yt[b], dim=-1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            rec = {"epoch": ep, "train_ade_m": 1000 * tot / n}
            if val is not None:
                p = self.predict(val[0], self.F)
                rec["val_ade_m"] = float(np.hypot(*(p - val[1]).transpose(2, 0, 1)).mean())
            self.history.append(rec)
        return self

    def predict(self, hist, F=None):
        torch = self.torch
        self.net.eval()
        Z = torch.tensor((to_frame(hist) - self.mu) / self.sd, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            out = np.concatenate([self.net(Z[i:i + 4096]).cpu().numpy() for i in range(0, len(Z), 4096)]) * 1000.0
        return from_frame(out, hist)


class GaussianLSTMPredictor(LSTMPredictor):

    def __init__(self, F, hidden=128, layers=2, epochs=30, lr=1e-3, batch=256, device=None, seed=0, dropout=0.0):
        import torch
        self.torch, self.F = torch, F
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        nn = torch.nn

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.lstm = nn.LSTM(4, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
                s.drop = nn.Dropout(dropout)
                s.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                                       nn.Linear(hidden, F * 4))

            def forward(s, z):
                h, _ = s.lstm(z)
                o = s.head(s.drop(h[:, -1])).view(-1, F, 4)
                return o[..., :2], o[..., 2:].clamp(-6, 4)

        self.net = Net().to(self.device)
        self.epochs, self.lr, self.batch = epochs, lr, batch
        self.mu = self.sd = None
        self.history = []

    def fit(self, hist, fut, val=None):
        torch = self.torch
        Z = to_frame(hist)
        self.mu, self.sd = Z.reshape(-1, 4).mean(0), Z.reshape(-1, 4).std(0) + 1e-6
        Zt = torch.tensor((Z - self.mu) / self.sd, dtype=torch.float32, device=self.device)
        Yt = torch.tensor(self._target(hist, fut) / 1000.0, dtype=torch.float32, device=self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        n = len(Zt)
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(n, device=self.device)
            tot = 0.0
            for i in range(0, n, self.batch):
                b = perm[i:i + self.batch]
                m, ls = self.net(Zt[b])
                nll = (0.5 * ((Yt[b] - m) / ls.exp()) ** 2 + ls).sum(-1).mean()
                opt.zero_grad()
                nll.backward()
                opt.step()
                tot += nll.item() * len(b)
            rec = {"epoch": ep, "train_nll": tot / n}
            if val is not None:
                p, _ = self.predict_dist(val[0])
                rec["val_ade_m"] = float(np.hypot(*(p - val[1]).transpose(2, 0, 1)).mean())
            self.history.append(rec)
        return self

    def _run(self, hist, train_mode):
        torch = self.torch
        self.net.train(train_mode)
        Z = torch.tensor((to_frame(hist) - self.mu) / self.sd, dtype=torch.float32, device=self.device)
        ms, ss = [], []
        with torch.no_grad():
            for i in range(0, len(Z), 4096):
                m, ls = self.net(Z[i:i + 4096])
                ms.append(m.cpu().numpy())
                ss.append(ls.exp().cpu().numpy())
        return np.concatenate(ms) * 1000.0, np.concatenate(ss) * 1000.0

    def predict_dist(self, hist):
        m, s = self._run(hist, False)
        return from_frame(m, hist), s

    def predict(self, hist, F=None):
        return self.predict_dist(hist)[0]

    def predict_mc(self, hist, T=30):
        runs = [self._run(hist, True) for _ in range(T)]
        M = np.stack([r[0] for r in runs])
        S2 = np.stack([r[1] ** 2 for r in runs])
        mean = M.mean(0)
        sig = np.sqrt(S2.mean(0) + M.var(0))
        self.net.eval()
        return from_frame(mean, hist), sig


class GaussianTransformerPredictor(GaussianLSTMPredictor):

    def __init__(self, F, d_model=64, heads=4, layers=2, ff=128, epochs=30, lr=1e-3, batch=256, device=None,
                 seed=0, dropout=0.1, H=20):
        import torch
        self.torch, self.F = torch, F
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        nn = torch.nn

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.inp = nn.Linear(4, d_model)
                s.pos = nn.Parameter(torch.zeros(1, H, d_model))
                layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, batch_first=True)
                s.enc = nn.TransformerEncoder(layer, layers)
                s.drop = nn.Dropout(dropout)
                s.head = nn.Sequential(nn.Linear(d_model, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, F * 4))

            def forward(s, z):
                h = s.enc(s.inp(z) + s.pos[:, :z.shape[1]])
                o = s.head(s.drop(h[:, -1])).view(-1, F, 4)
                return o[..., :2], o[..., 2:].clamp(-6, 4)

        self.net = Net().to(self.device)
        self.epochs, self.lr, self.batch = epochs, lr, batch
        self.mu = self.sd = None
        self.history = []

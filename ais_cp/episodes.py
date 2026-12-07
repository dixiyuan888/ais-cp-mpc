"""Replay episodes aligned with the prediction samples, and prediction windows at random replanning steps."""
from dataclasses import dataclass

import numpy as np

from .config import CFG, Config


@dataclass
class Episodes:
    group: np.ndarray
    enc_id: np.ndarray
    t0: np.ndarray
    tgt_ship: np.ndarray
    own_ship: np.ndarray
    tgt: np.ndarray
    own: np.ndarray
    dcpa0: np.ndarray
    tcpa0: np.ndarray
    pass_side: np.ndarray

    def __len__(self):
        return len(self.group)

    def subset(self, m):
        return Episodes(**{k: getattr(self, k)[m] for k in self.__dataclass_fields__})

    def save(self, path):
        np.savez_compressed(path, **{k: getattr(self, k) for k in self.__dataclass_fields__})

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        return Episodes(**{k: z[k] for k in Episodes.__dataclass_fields__})

    @staticmethod
    def concat(parts):
        parts = [p for p in parts if len(p)]
        return Episodes(**{k: np.concatenate([getattr(p, k) for p in parts]) for k in Episodes.__dataclass_fields__})

    def valid_steps(self, i, H):
        ok = np.isfinite(self.tgt[i, H:, 0]) & np.isfinite(self.own[i, H:, 0])
        return int(np.argmin(ok)) if not ok.all() else len(ok)


def _long_window(tr, i, p, H, R):
    s, e = tr.offsets[i], tr.offsets[i + 1]
    idx = s + np.arange(p - H + 1, p + R + 1)
    out = np.full((H + R, 4), np.nan)
    ok = idx < e
    out[ok] = np.stack([tr.x[idx[ok]], tr.y[idx[ok]], tr.sog[idx[ok]], tr.cog[idx[ok]]], axis=-1)
    return out


def build_episodes(tr, rows, track_of, pos_in, cfg: Config = CFG, enc_offset=0, replay_steps=40):
    from .encounters import pair_samples
    H, R = cfg.history_steps, replay_steps
    out = {k: [] for k in Episodes.__dataclass_fields__}
    for e, (a, b, d, tc) in enumerate(rows):
        for own, tgt, group, side in pair_samples(tr, a, b, cfg):
            for k, v in (("group", group), ("enc_id", enc_offset + e), ("t0", tr.t[tgt]),
                         ("tgt_ship", tr.ship[track_of[tgt]]), ("own_ship", tr.ship[track_of[own]]),
                         ("tgt", _long_window(tr, track_of[tgt], pos_in[tgt], H, R)),
                         ("own", _long_window(tr, track_of[own], pos_in[own], H, R)),
                         ("dcpa0", d), ("tcpa0", tc), ("pass_side", side or "")):
                out[k].append(v)
    if not out["group"]:
        z = lambda *s: np.zeros((0,) + s)
        return Episodes(np.array([], dtype=str), np.array([], dtype=int), np.array([], dtype=np.int64),
                        np.array([], dtype=str), np.array([], dtype=str), z(H + R, 4), z(H + R, 4), z(), z(),
                        np.array([], dtype=str))
    return Episodes(**{k: np.array(v) for k, v in out.items()})


def target_valid_steps(ep: Episodes, H=CFG.history_steps):
    ok = np.isfinite(ep.tgt[:, H:, 0])
    return np.where(ok.all(1), ok.shape[1], np.argmin(ok, axis=1))


def window_samples(ep: Episodes, F, mode="random", seed=0, H=CFG.history_steps, dt=CFG.resample_s):
    from .encounters import Samples
    L = target_valid_steps(ep, H)
    assert np.all(L >= F), "every episode must record at least F target steps"
    if mode == "onset":
        k = np.zeros(len(ep), int)
    elif mode == "random":
        k = np.random.default_rng(seed).integers(0, L - F + 1)
    else:
        raise ValueError(mode)
    n = np.arange(len(ep))[:, None]
    ih, iff = k[:, None] + np.arange(H)[None], H + k[:, None] + np.arange(F)[None]
    s = Samples(group=ep.group, enc_id=ep.enc_id, t0=ep.t0 + k * dt, hist=ep.tgt[n, ih], fut=ep.tgt[n, iff, :2],
                own_hist=ep.own[n, ih], own_fut=ep.own[n, iff, :2], dcpa0=ep.dcpa0, tcpa0=ep.tcpa0,
                pass_side=ep.pass_side)
    return s, k

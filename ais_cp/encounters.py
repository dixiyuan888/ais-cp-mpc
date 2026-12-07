"""Encounter detection, COLREGs encounter groups (Rules 13-15) and prediction samples."""
from dataclasses import dataclass

import numpy as np

from .config import CFG, NM, Config
from .geometry import bearing, cpa, velocity
from .preprocess import Tracks

GROUPS = ("HO", "CR_standon", "CR_giveway", "OT_overtaken", "OT_overtaking", "PASS")


def _rel_bearing_deg(obs, other):
    return float(np.degrees(np.mod(bearing(other["x"] - obs["x"], other["y"] - obs["y"]) - obs["cog"], 2 * np.pi)))


def _side(b):
    if 0.0 < b < 180.0:
        return "stbd"
    if 180.0 < b < 360.0:
        return "port"
    return "line"


def classify_pair(A, B, head_on_deg):
    bAB = _rel_bearing_deg(A, B)
    bBA = _rel_bearing_deg(B, A)
    if 112.5 < bBA < 247.5 and A["sog"] > B["sog"]:
        return "overtaking", "OT_overtaking", "OT_overtaken", None
    if 112.5 < bAB < 247.5 and B["sog"] > A["sog"]:
        return "overtaking", "OT_overtaken", "OT_overtaking", None
    dcourse = float(np.degrees(np.mod(B["cog"] - A["cog"], 2 * np.pi)))
    ahead = lambda b: b <= head_on_deg or b >= 360.0 - head_on_deg
    if abs(dcourse - 180.0) <= head_on_deg and (ahead(bAB) or ahead(bBA)):
        return "head_on", "HO", "HO", None
    sA, sB = _side(bAB), _side(bBA)
    if sA == "stbd" and sB == "port":
        return "crossing", "CR_giveway", "CR_standon", None
    if sA == "port" and sB == "stbd":
        return "crossing", "CR_standon", "CR_giveway", None
    side = sA if sA == sB else "mixed"
    return "passing", "PASS", "PASS", side


@dataclass
class Samples:
    group: np.ndarray
    enc_id: np.ndarray
    t0: np.ndarray
    hist: np.ndarray
    fut: np.ndarray
    own_hist: np.ndarray
    own_fut: np.ndarray
    dcpa0: np.ndarray
    tcpa0: np.ndarray
    pass_side: np.ndarray

    def __len__(self):
        return len(self.group)

    def subset(self, m):
        return Samples(**{k: getattr(self, k)[m] for k in self.__dataclass_fields__})

    def save(self, path):
        np.savez_compressed(path, **{k: getattr(self, k) for k in self.__dataclass_fields__})

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        return Samples(**{k: z[k] for k in Samples.__dataclass_fields__})

    @staticmethod
    def concat(parts):
        parts = [p for p in parts if len(p)]
        return Samples(**{k: np.concatenate([getattr(p, k) for p in parts]) for k in Samples.__dataclass_fields__})


def _window(tr: Tracks, i, p, H, F):
    s = tr.offsets[i]
    idx_h = s + np.arange(p - H + 1, p + 1)
    idx_f = s + np.arange(p + 1, p + F + 1)
    hist = np.stack([tr.x[idx_h], tr.y[idx_h], tr.sog[idx_h], tr.cog[idx_h]], axis=-1)
    fut = np.stack([tr.x[idx_f], tr.y[idx_f]], axis=-1)
    return hist, fut


def extract(tr: Tracks, cfg: Config = CFG, enc_offset=0) -> Samples:
    H, F = cfg.history_steps, cfg.horizon_steps
    if tr.offsets[-1] == 0:
        return _empty(H, F)
    rows, track_of, pos_in = find_pairs(tr, cfg)
    return _build(tr, rows, track_of, pos_in, cfg, enc_offset)


def extract_with_episodes(tr: Tracks, cfg: Config = CFG, enc_offset=0, replay_steps=40):
    from .episodes import build_episodes
    H, F = cfg.history_steps, cfg.horizon_steps
    if tr.offsets[-1] == 0:
        return _empty(H, F), build_episodes(tr, [], None, None, cfg, enc_offset, replay_steps)
    rows, track_of, pos_in = find_pairs(tr, cfg)
    return (_build(tr, rows, track_of, pos_in, cfg, enc_offset),
            build_episodes(tr, rows, track_of, pos_in, cfg, enc_offset, replay_steps))


def find_pairs(tr: Tracks, cfg: Config = CFG):
    H, F = cfg.history_steps, cfg.horizon_steps
    n_pts = tr.offsets[-1]
    track_of = np.repeat(np.arange(len(tr)), np.diff(tr.offsets))
    pos_in = np.arange(n_pts) - tr.offsets[track_of]
    length = np.diff(tr.offsets)[track_of]
    eligible = (pos_in >= H - 1) & (pos_in + F <= length - 1)
    order = np.argsort(tr.t, kind="stable")
    t_sorted = tr.t[order]
    bounds = np.flatnonzero(np.diff(t_sorted)) + 1
    seen = set()
    rows = []
    for grp in np.split(order, bounds):
        grp = grp[eligible[grp]]
        if len(grp) < 2:
            continue
        x, y = tr.x[grp], tr.y[grp]
        vx, vy = velocity(tr.sog[grp], tr.cog[grp])
        ii, jj = np.triu_indices(len(grp), 1)
        px, py = x[jj] - x[ii], y[jj] - y[ii]
        rng = np.hypot(px, py)
        tcpa, dcpa = cpa(px, py, vx[jj] - vx[ii], vy[jj] - vy[ii])
        ok = ((rng < cfg.enc_range_nm * NM) & (tcpa > 0) & (tcpa < cfg.enc_tcpa_max_s)
              & (dcpa < cfg.enc_dcpa_nm * NM))
        for a, b, d, tc in zip(grp[ii[ok]], grp[jj[ok]], dcpa[ok], tcpa[ok]):
            ta, tb = track_of[a], track_of[b]
            if tr.ship[ta] == tr.ship[tb]:
                continue
            key = (min(ta, tb), max(ta, tb))
            if key in seen:
                continue
            seen.add(key)
            rows.append((a, b, d, tc))
    return rows, track_of, pos_in


def pair_samples(tr, a, b, cfg):
    state = lambda k: {"x": tr.x[k], "y": tr.y[k], "sog": tr.sog[k], "cog": tr.cog[k]}
    situation, g_if_a, g_if_b, side = classify_pair(state(a), state(b), cfg.head_on_deg)
    if situation in ("head_on", "passing"):
        return [(b, a, g_if_a, side)]
    return [(b, a, g_if_a, side), (a, b, g_if_b, side)]


def _build(tr, rows, track_of, pos_in, cfg, enc_offset):
    H, F = cfg.history_steps, cfg.horizon_steps
    out = {k: [] for k in Samples.__dataclass_fields__}
    for e, (a, b, d, tc) in enumerate(rows):
        for own, tgt, group, side in pair_samples(tr, a, b, cfg):
            th, tf = _window(tr, track_of[tgt], pos_in[tgt], H, F)
            oh, of = _window(tr, track_of[own], pos_in[own], H, F)
            for k, v in (("group", group), ("enc_id", enc_offset + e), ("t0", tr.t[tgt]), ("hist", th),
                         ("fut", tf), ("own_hist", oh), ("own_fut", of), ("dcpa0", d), ("tcpa0", tc),
                         ("pass_side", side or "")):
                out[k].append(v)
    if not out["group"]:
        return _empty(H, F)
    return Samples(**{k: np.array(v) for k, v in out.items()})


def _empty(H, F):
    z = lambda *s: np.zeros((0,) + s)
    return Samples(np.array([], dtype=str), np.array([], dtype=int), np.array([], dtype=np.int64),
                   z(H, 4), z(F, 2), z(H, 4), z(F, 2), z(), z(), np.array([], dtype=str))

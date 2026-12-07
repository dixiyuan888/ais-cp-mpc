"""AIS cleaning, MMSI anonymisation (salted SHA-256), track splitting, 30 s resampling and projection."""
import hashlib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CFG, KN, Config
from .geometry import project


@dataclass
class Tracks:
    ship: np.ndarray
    offsets: np.ndarray
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    sog: np.ndarray
    cog: np.ndarray

    def __len__(self):
        return len(self.ship)

    def track(self, i):
        s, e = self.offsets[i], self.offsets[i + 1]
        return self.t[s:e], self.x[s:e], self.y[s:e], self.sog[s:e], self.cog[s:e]

    def save(self, path):
        np.savez_compressed(path, ship=self.ship, offsets=self.offsets, t=self.t, x=self.x,
                            y=self.y, sog=self.sog, cog=self.cog)

    @staticmethod
    def load(path):
        z = np.load(path, allow_pickle=False)
        return Tracks(**{k: z[k] for k in ("ship", "offsets", "t", "x", "y", "sog", "cog")})

    @staticmethod
    def concat(parts):
        parts = [p for p in parts if len(p)]
        if not parts:
            return Tracks(np.array([], dtype=str), np.array([0]), *(np.array([]) for _ in range(5)))
        offs, base = [np.array([0])], 0
        for p in parts:
            offs.append(p.offsets[1:] + base)
            base += p.offsets[-1]
        cat = lambda k: np.concatenate([getattr(p, k) for p in parts])
        return Tracks(cat("ship"), np.concatenate(offs), cat("t"), cat("x"), cat("y"), cat("sog"), cat("cog"))


def anonymise(mmsi, salt):
    return np.array([hashlib.sha256(f"{salt}:{m}".encode()).hexdigest()[:12] for m in mmsi])


def read_day(zip_path, cfg: Config = CFG, chunksize=1_000_000) -> pd.DataFrame:
    cols = cfg.columns
    inv = {v: k for k, v in cols.items()}
    keep = []
    with zipfile.ZipFile(zip_path) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        with zf.open(name) as fh:
            for ch in pd.read_csv(fh, usecols=list(cols.values()), chunksize=chunksize, low_memory=False):
                ch = ch.rename(columns=inv)
                lat = pd.to_numeric(ch["lat"], errors="coerce")
                lon = pd.to_numeric(ch["lon"], errors="coerce")
                m = (lat.between(*cfg.bbox_lat) & lon.between(*cfg.bbox_lon)
                     & ch["mobile"].isin(cfg.mobile_types))
                keep.append(ch.loc[m])
    df = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame(columns=list(cols))
    df["time"] = pd.to_datetime(df["timestamp"], format=cfg.timestamp_format, utc=True)
    for c in ("lat", "lon", "sog", "cog", "heading", "length"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def clean(df: pd.DataFrame, cfg: Config = CFG) -> pd.DataFrame:
    df = df.dropna(subset=["mmsi", "time", "lat", "lon", "sog", "cog"])
    df = df[(df["sog"] >= cfg.min_sog_kn) & (df["sog"] <= cfg.max_sog_kn)
            & (df["cog"] >= 0) & (df["cog"] < 360)]
    df = df.sort_values(["mmsi", "time"]).drop_duplicates(["mmsi", "time"])
    x, y = project(df["lat"].to_numpy(), df["lon"].to_numpy(), cfg.ref_lat, cfg.ref_lon)
    df = df.assign(x=x, y=y)
    same = df["mmsi"].eq(df["mmsi"].shift())
    dt_s = df["time"].diff().dt.total_seconds()
    dist = np.hypot(df["x"].diff(), df["y"].diff())
    implied = dist / dt_s.replace(0, np.nan)
    bad = same & (implied > cfg.max_implied_speed_kn * KN)
    return df.loc[~bad]


def _resample_segment(t, x, y, sog, cog, step):
    t0 = int(np.ceil(t[0] / step) * step)
    t1 = int(np.floor(t[-1] / step) * step)
    if t1 <= t0:
        return None
    g = np.arange(t0, t1 + 1, step, dtype=np.int64)
    xi, yi, si = (np.interp(g, t, v) for v in (x, y, sog))
    ci = np.mod(np.arctan2(np.interp(g, t, np.sin(cog)), np.interp(g, t, np.cos(cog))), 2 * np.pi)
    return g, xi, yi, si, ci


def build_tracks(df: pd.DataFrame, cfg: Config = CFG) -> Tracks:
    step = cfg.resample_s
    min_len = cfg.history_steps + cfg.horizon_steps + 1
    ships, offs, T, X, Y, S, C = [], [0], [], [], [], [], []
    ids = anonymise(df["mmsi"].astype("int64").to_numpy(), cfg.hash_salt) if len(df) else np.array([])
    df = df.assign(ship=ids)
    for sid, g in df.groupby("ship", sort=False):
        t = g["time"].dt.tz_convert(None).to_numpy().astype("datetime64[s]").astype(np.int64)
        x, y = g["x"].to_numpy(), g["y"].to_numpy()
        sog = g["sog"].to_numpy() * KN
        cog = np.radians(g["cog"].to_numpy())
        cuts = np.where(np.diff(t) > cfg.gap_split_s)[0] + 1
        for seg in np.split(np.arange(len(t)), cuts):
            if len(seg) < 2:
                continue
            r = _resample_segment(t[seg], x[seg], y[seg], sog[seg], cog[seg], step)
            if r is None or len(r[0]) < min_len:
                continue
            ships.append(sid)
            for lst, arr in zip((T, X, Y, S, C), r):
                lst.append(arr)
            offs.append(offs[-1] + len(r[0]))
    if not ships:
        return Tracks.concat([])
    return Tracks(np.array(ships), np.array(offs), np.concatenate(T), np.concatenate(X),
                  np.concatenate(Y), np.concatenate(S), np.concatenate(C))


def process_day(zip_path, out_dir, cfg: Config = CFG):
    df = clean(read_day(zip_path, cfg), cfg)
    tr = build_tracks(df, cfg)
    out = Path(out_dir) / (Path(zip_path).stem + ".npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    tr.save(out)
    return out, {"rows_in_bbox": int(len(df)), "tracks": int(len(tr)), "points": int(tr.offsets[-1])}

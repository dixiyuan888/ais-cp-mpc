"""Synthetic one-day AIS archive for the tests."""
import io
import zipfile

import numpy as np

from ais_cp.config import CFG, KN
from ais_cp.geometry import EARTH_R

HEADER = ["# Timestamp", "Type of mobile", "MMSI", "Latitude", "Longitude", "Navigational status", "ROT",
          "SOG", "COG", "Heading", "IMO", "Callsign", "Name", "Ship type", "Cargo type", "Width", "Length",
          "Type of position fixing device", "Draught", "Destination", "ETA", "Data source type", "A", "B", "C", "D"]


def unproject(x, y):
    k = np.pi / 180.0 * EARTH_R
    return CFG.ref_lat + y / k, CFG.ref_lon + x / (k * np.cos(np.radians(CFG.ref_lat)))


def ship_rows(mmsi, x0, y0, cog_deg, sog_kn, t_start, dur, mobile="Class A", rng=None, dt=10):
    rows = []
    v = sog_kn * KN
    c = np.radians(cog_deg)
    for t in np.arange(0, dur, dt):
        x = x0 + v * np.sin(c) * t + rng.normal(0, 3)
        y = y0 + v * np.cos(c) * t + rng.normal(0, 3)
        lat, lon = unproject(x, y)
        ts = t_start + int(t)
        hh, mm, ss = ts // 3600, (ts % 3600) // 60, ts % 60
        stamp = f"01/06/2025 {hh:02d}:{mm:02d}:{ss:02d}"
        rows.append([stamp, mobile, mmsi, f"{lat:.6f}", f"{lon:.6f}", "Under way using engine", "0",
                     f"{sog_kn + rng.normal(0, 0.1):.1f}", f"{cog_deg % 360:.1f}", f"{cog_deg % 360:.0f}",
                     "", "", "", "Cargo", "", "20", "120", "GPS", "7.0", "", "", "AIS", "", "", "", ""])
    return rows


def write_fixture(path, seed=0):
    rng = np.random.default_rng(seed)
    T, D = 5, 2400
    rows = []
    rows += ship_rows(219000001, -12 * KN * 1500, 0, 90, 12, T, D, rng=rng)
    rows += ship_rows(219000002, 0, -10 * KN * 1500, 0, 10, T, D, rng=rng)
    rows += ship_rows(219000003, 15000, -6000, 0, 10, T, D, rng=rng)
    rows += ship_rows(219000004, 15100, 6000, 180, 10, T, D, rng=rng)
    rows += ship_rows(219000005, -15000, 0, 0, 8, T, D, rng=rng)
    rows += ship_rows(219000006, -14800, -6000, 0, 15, T, D, rng=rng)
    rows += ship_rows(219000009, 0, 24000, 0, 10, T, D, rng=rng)
    rows += ship_rows(219000010, -1200, 36000, 180, 10, T, D, rng=rng)
    rows += ship_rows(219000007, 0, 3000, 270, 9, T, D, mobile="Class B", rng=rng)
    rows += ship_rows(219000008, 200000, 0, 0, 10, T, D, rng=rng)
    buf = io.StringIO()
    buf.write(",".join(HEADER) + "\n")
    for r in rows:
        buf.write(",".join(map(str, r)) + "\n")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("aisdk-2025-06-01.csv", buf.getvalue())
    return path

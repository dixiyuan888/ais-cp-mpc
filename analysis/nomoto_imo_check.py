"""Turning and initial-turning criteria of the IMO manoeuvrability standards (MSC.137(76)) applied to the planner's
Nomoto parameters.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ais_cp.planner import PlannerConfig

cfg = PlannerConfig()
K, T, dt = cfg.nomoto_K, cfg.nomoto_T, 0.1


def turn(V, rudder_deg, until_deg):
    x = y = psi = r = 0.0
    d = math.radians(rudder_deg)
    path = [(0.0, 0.0, 0.0)]
    while math.degrees(psi) < until_deg:
        r += dt * (K * d - r) / T
        psi += dt * r
        x += dt * V * math.sin(psi)
        y += dt * V * math.cos(psi)
        path.append((x, y, psi))
    return np.array(path)


for kn in (8, 12, 16):
    V = kn * 1852 / 3600
    p = turn(V, 35, 180)
    advance = p[np.argmin(np.abs(p[:, 2] - math.pi / 2)), 1]
    tactical = p[-1, 0]
    q = turn(V, 10, 10)
    dist10 = float(np.sum(np.hypot(np.diff(q[:, 0]), np.diff(q[:, 1]))))
    Lmin = max(advance / 4.5, tactical / 5.0, dist10 / 2.5)
    print(f"V={kn:2d} kn: steady turn rate at 35 deg {math.degrees(K * math.radians(35)):.2f} deg/s, advance {advance:5.0f} m, "
          f"tactical diameter {tactical:5.0f} m, 10/10 track reach {dist10:4.0f} m -> criteria met for L >= {Lmin:4.0f} m")

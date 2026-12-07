"""Calm-water checks of the KVLCC2 MMG model: R0' from the turning and zig-zag tests, first-order Nomoto fit and
autopilot gains.
"""
import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ais_cp import mmg

U0 = 15.5 * mmg.KN
TABLE6 = {"+35": {"AD": 3.62, "DT": 3.71}, "-35": {"AD": 3.56, "DT": 3.59}}
TABLE7 = {"+10": {"osa1": 5.8, "osa2": 20.5}, "-10": {"osa1": 8.8, "osa2": 12.6},
          "+20": {"osa1": 11.8}, "-20": {"osa1": 16.1}}
R0_GRID = [round(0.008 + 0.0005 * k, 4) for k in range(29)]
TOL_TURN, TOL_OSA1, TOL_OSA2 = 0.05, 2.0, 3.0
LADDER = [2.0, 1.5, 1.0, 0.75, 0.5]
AP_SPEEDS_KN = [4, 8, 12, 16]


def turning(R0, sign, tmax=3000.0):
    sh = mmg.MMGShip(0.0, 0.0, 0.0, U0, R0=R0)
    psi_prev, p_prev = 0.0, (0.0, 0.0)
    out = {}
    while sh.t < tmax and "DT" not in out:
        sh.step(sign * mmg.RUDDER_MAX)
        psi = sign * sh.s[2]
        for key, target, comp in (("AD", math.pi / 2, 1), ("DT", math.pi, 0)):
            if key not in out and psi_prev < target <= psi:
                f = (target - psi_prev) / (psi - psi_prev)
                val = p_prev[comp] + f * (sh.s[comp] - p_prev[comp])
                out[key] = abs(val) / mmg.L
        psi_prev, p_prev = psi, (sh.s[0], sh.s[1])
    return out


def zigzag(R0, sign, amp_deg, reversals=4, tmax=4000.0, record=False):
    A = math.radians(amp_deg)
    sh = mmg.MMGShip(0.0, 0.0, 0.0, U0, R0=R0)
    s, cmd, nrev = sign, sign * A, 0
    peak = [None, None]
    rec = []
    while sh.t < tmax and nrev <= reversals:
        if record:
            rec.append((sh.t, sh.s[5], sh.delta))
        sh.step(cmd)
        h = sign * sh.s[2]
        if nrev == 0 and h >= A:
            nrev, cmd = 1, -sign * A
        elif nrev % 2 == 1 and h <= -A:
            nrev, cmd = nrev + 1, sign * A
        elif nrev % 2 == 0 and nrev > 0 and h >= A:
            nrev, cmd = nrev + 1, -sign * A
        if nrev == 1:
            peak[0] = h if peak[0] is None else max(peak[0], h)
        elif nrev == 2:
            peak[1] = -h if peak[1] is None else max(peak[1], -h)
    res = {"osa1": math.degrees(peak[0] - A), "osa2": math.degrees(peak[1] - A) if peak[1] is not None else None}
    if record:
        res["series"] = rec
    return res


def score(R0):
    t = {k: turning(R0, s) for k, s in (("+35", 1), ("-35", -1))}
    z = {"+10": zigzag(R0, 1, 10), "-10": zigzag(R0, -1, 10), "+20": zigzag(R0, 1, 20), "-20": zigzag(R0, -1, 20)}
    rel = {f"{k}_{m}": t[k][m] / TABLE6[k][m] - 1 for k in TABLE6 for m in ("AD", "DT")}
    dosa = {f"{k}_{m}": z[k][m] - v for k, d in TABLE7.items() for m, v in d.items()}
    return {"R0": R0, "turning": t, "zigzag": z, "turning_rel_err": rel, "osa_err_deg": dosa,
            "sse_turning": float(sum(e * e for e in rel.values()))}


def identify_nomoto(R0):
    ser = np.array(zigzag(R0, 1, 10, reversals=5, record=True)["series"])
    r, d = ser[:, 1], ser[:, 2]
    X = np.stack([r[:-1], d[:-1]], 1)
    (a, b), *_ = np.linalg.lstsq(X, r[1:], rcond=None)
    h = 0.5
    T = -h / math.log(a)
    K = b / (1 - a)
    pred = X @ np.array([a, b])
    r2 = 1 - np.sum((r[1:] - pred) ** 2) / np.sum((r[1:] - r[1:].mean()) ** 2)
    return {"K_per_s": K, "T_s": T, "K_prime": K * mmg.L / U0, "T_prime": T * U0 / mmg.L, "r2_one_step": float(r2),
            "n_samples": int(len(r) - 1)}


def step_response(R0, Kp_, Tp_, wn_prime, V_kn, step_deg=30.0):
    V = V_kn * mmg.KN
    sh = mmg.MMGShip(0.0, 0.0, 0.0, V, R0=R0)
    ap = mmg.PDAutopilot(V, Kp_, Tp_, wn_prime)
    tL = mmg.L / V
    T_end = 40 * tL
    psi_c = math.radians(step_deg)
    t, psi, dl = [], [], []
    while sh.t < T_end:
        sh.step(ap(psi_c, sh.s[2], sh.s[5]))
        t.append(sh.t); psi.append(math.degrees(sh.s[2])); dl.append(math.degrees(sh.delta))
    t, psi, dl = np.array(t), np.array(psi), np.array(dl)
    e = psi - step_deg
    out_band = np.flatnonzero(np.abs(e) > 1.0)
    t_settle = float(t[out_band[-1]]) if len(out_band) else 0.0
    w = t >= 30 * tL
    res = {"V_kn": V_kn, "overshoot_deg": float(max(0.0, e.max())), "t_settle_s": t_settle,
           "t_settle_prime": t_settle / tL, "rudder_pp_tail_deg": float(np.ptp(dl[w])),
           "heading_pp_tail_deg": float(np.ptp(psi[w])), "max_abs_rudder_deg": float(np.abs(dl).max())}
    res["pass"] = bool(res["overshoot_deg"] <= 5.0 and res["t_settle_prime"] <= 15.0 and res["rudder_pp_tail_deg"] < 1.0
                       and res["heading_pp_tail_deg"] < 0.2)
    return res


def asymmetry_diagnostic(R0):
    out = {}
    def run(tag):
        t = {k: turning(R0, s) for k, s in (("+35", 1), ("-35", -1))}
        out[tag] = {k: {m: round(v[m], 4) for m in ("AD", "DT")} for k, v in t.items()}
    run("xP=-0.48 (used)")
    keep = mmg.XP_
    for xp in (-0.40, -0.50, 0.0):
        mmg.XP_ = xp
        run(f"xP={xp:+.2f}")
    mmg.XP_ = keep
    out["table6"] = TABLE6
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    grid = [score(R0) for R0 in R0_GRID]
    for g in grid:
        t = g["turning"]
        print(f"R0'={g['R0']:.4f}  +35: AD {t['+35']['AD']:.2f} DT {t['+35']['DT']:.2f}   -35: AD {t['-35']['AD']:.2f} "
              f"DT {t['-35']['DT']:.2f}   OSA +10 {g['zigzag']['+10']['osa1']:.1f}/{g['zigzag']['+10']['osa2']:.1f} "
              f"-10 {g['zigzag']['-10']['osa1']:.1f}/{g['zigzag']['-10']['osa2']:.1f} +20 {g['zigzag']['+20']['osa1']:.1f} "
              f"-20 {g['zigzag']['-20']['osa1']:.1f}   sse {g['sse_turning']:.5f}", flush=True)
    best = min(grid, key=lambda g: g["sse_turning"])
    osa2_keys = {"+10_osa2", "-10_osa2"}
    acc = {"turning_within_5pct": all(abs(e) <= TOL_TURN for e in best["turning_rel_err"].values()),
           "osa1_within_2deg": all(abs(e) <= TOL_OSA1 for k, e in best["osa_err_deg"].items() if k not in osa2_keys),
           "osa2_within_3deg": all(abs(e) <= TOL_OSA2 for k, e in best["osa_err_deg"].items() if k in osa2_keys)}
    acc["pass"] = all(acc.values())
    print(f"selected R0' = {best['R0']}  acceptance {acc}", flush=True)
    res = {"created_utc": dt.datetime.now(dt.UTC).isoformat(), "U0_kn": 15.5, "targets": {"table6": TABLE6, "table7": TABLE7},
           "tolerances": {"turning_rel": TOL_TURN, "osa1_deg": TOL_OSA1, "osa2_deg": TOL_OSA2},
           "grid": grid, "selected_R0": best["R0"], "acceptance": acc}
    res["asymmetry_diagnostic"] = asymmetry_diagnostic(best["R0"])
    if acc["pass"]:
        nom = identify_nomoto(best["R0"])
        res["nomoto_identification"] = nom
        print(f"Nomoto fit: K' {nom['K_prime']:.4f}  T' {nom['T_prime']:.4f}  (K {nom['K_per_s']:.5f} 1/s, "
              f"T {nom['T_s']:.1f} s, one-step R2 {nom['r2_one_step']:.4f})", flush=True)
        ladder = []
        for wn in LADDER:
            runs = [step_response(best["R0"], nom["K_prime"], nom["T_prime"], wn, v) for v in AP_SPEEDS_KN]
            ok = all(r["pass"] for r in runs)
            ladder.append({"wn_prime": wn, "runs": runs, "pass": ok})
            for r in runs:
                print(f"  wn'={wn:<4} V={r['V_kn']:>2} kn  overshoot {r['overshoot_deg']:.2f}  t_settle' "
                      f"{r['t_settle_prime']:.1f}  rudder p-p tail {r['rudder_pp_tail_deg']:.3f}  heading p-p tail "
                      f"{r['heading_pp_tail_deg']:.4f}  max rudder {r['max_abs_rudder_deg']:.1f}  pass {r['pass']}", flush=True)
            if ok:
                break
        res["autopilot_ladder"] = ladder
        res["selected_wn_prime"] = next((l["wn_prime"] for l in ladder if l["pass"]), None)
        print(f"selected wn' = {res['selected_wn_prime']}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "mmg_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

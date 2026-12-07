"""Executing-ship sensitivity analysis (E0-E3): E0 regression check against the main run, decision rules R1 and R2,
changes from E0 and entries by reference-speed band.
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from main_analysis import holm, mcnemar, paired_wilcoxon

OURS = "cp_mondrian_adaptive"
R1_OTHER = "point_dsafe"
R2_OTHERS = ("cp_mondrian_fixed", "cp_mondrian_unionbound", "cp_mondrian_iso")
D2_OTHER = "cp_global_adaptive"
SPLITS = ("test", "xseason")
CONDS = ("E1", "E2", "E3")
ALPHA = 0.05
LATE_START_S = 300.0
SLOW_KN = 4.0
KN = 1852.0 / 3600.0
IGNORE = {"plan_ms_mean"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(run_dir):
    J = json.loads((Path(run_dir) / "batch.json").read_text())
    return J["meta"], {sp: J["results"][sp]["rows"] for sp in J["results"]}


def by_method(rows):
    out = {}
    for r in rows:
        if r["tcpa0_s"] >= LATE_START_S:
            out.setdefault(r["method"], {})[r["episode"]] = r
    return out


def check_e0(e0_dir, ref_dir="runs/batch", splits=SPLITS):
    _, E0 = load(e0_dir)
    _, FB = load(ref_dir)
    rep = {"e0": str(e0_dir), "reference": str(ref_dir), "splits": {}}
    ok = True
    for sp in splits:
        a, b = by_method(E0[sp]), by_method(FB[sp])
        methods = sorted(set(a) & set(b))
        n_rows, diffs, missing = 0, [], []
        for m in methods:
            miss = sorted(set(b[m]) - set(a[m]))
            if miss:
                missing.append((m, len(miss)))
            for e, r in a[m].items():
                ref = b[m].get(e)
                if ref is None:
                    missing.append((m, e))
                    continue
                n_rows += 1
                for k, v in ref.items():
                    if k not in IGNORE and r.get(k) != v:
                        diffs.append({"method": m, "episode": e, "field": k, "e0": r.get(k), "reference": v})
        rep["splits"][sp] = {"methods": methods, "rows_compared": n_rows, "n_differences": len(diffs),
                             "differences_first": diffs[:20], "missing": missing[:20]}
        ok &= not diffs and not missing and n_rows > 0
    rep["pass"] = bool(ok)
    return rep


def stats(R):
    a = lambda k: np.array([r[k] for r in R], float)
    out = {"n": len(R), "n_viol_dsafe": int(a("viol_dsafe").sum()), "viol_dsafe_rate": float(a("viol_dsafe").mean()),
           "near_collision_rate_lt_185m": float((a("min_dist_m") < 185.2).mean()),
           "min_dist_median_m": float(np.median(a("min_dist_m"))), "min_dist_p05_m": float(np.quantile(a("min_dist_m"), .05)),
           "lost_progress_mean_m": float(a("lost_progress_m").mean()),
           "lost_progress_median_m": float(np.median(a("lost_progress_m"))),
           "emergency_episode_rate": float((a("emergency_steps") > 0).mean()),
           "rule_violation_episode_rate": float((a("rule_violation_steps") > 0).mean()),
           "rule_departure_episode_rate": float((a("rule_departure_steps") > 0).mean()),
           "bow_crossing_within_1nm_rate": float(np.mean([r["bow_crossing"] and r["bow_crossing_dist_m"] <= 1852 for r in R])),
           "kinematic_noact_viol_rate": float(a("ref_viol_dsafe").mean())}
    if "plant_noact_viol_dsafe" in R[0]:
        out["plant_noact_viol_rate"] = float(a("plant_noact_viol_dsafe").mean())
        out["plant_noact_min_dist_median_m"] = float(np.median(a("plant_noact_min_dist_m")))
    if "max_abs_rudder_deg" in R[0]:
        out["max_abs_rudder_median_deg"] = float(np.median(a("max_abs_rudder_deg")))
        out["max_abs_rudder_p90_deg"] = float(np.quantile(a("max_abs_rudder_deg"), .9))
        out["max_abs_drift_median_deg"] = float(np.median(a("max_abs_drift_deg")))
        out["max_abs_drift_p90_deg"] = float(np.quantile(a("max_abs_drift_deg"), .9))
    return out


def paired(by, other, eps):
    A, B = [by[OURS][e] for e in eps], [by[other][e] for e in eps]
    return {"viol": mcnemar([r["viol_dsafe"] for r in A], [r["viol_dsafe"] for r in B]),
            "lost_progress": paired_wilcoxon([r["lost_progress_m"] for r in A], [r["lost_progress_m"] for r in B]),
            "min_dist": paired_wilcoxon([r["min_dist_m"] for r in A], [r["min_dist_m"] for r in B])}


def analyse(runs, out_dir, splits=SPLITS, reference="runs/batch"):
    res = {"created_utc": dt.datetime.now(dt.UTC).isoformat(),
           "script_sha256": sha(__file__), "inputs": {}, "conditions": {}}
    data = {}
    for cond, d in runs.items():
        meta, rows = load(d)
        data[cond] = {sp: by_method(rows[sp]) for sp in rows}
        res["inputs"][cond] = {"dir": str(d), "batch_sha256": sha(Path(d) / "batch.json"), "plant": meta.get("plant")}
    if "E0" in runs:
        res["E0_regression"] = check_e0(runs["E0"], reference, splits)
    for cond, D in data.items():
        for sp, by in D.items():
            res["conditions"].setdefault(cond, {})[sp] = {m: stats(list(R.values())) for m, R in by.items()}
    r1 = []
    for cond in CONDS:
        for sp in splits:
            by = data.get(cond, {}).get(sp)
            if not by:
                continue
            eps = sorted(set(by[OURS]) & set(by[R1_OTHER]))
            r1.append({"cond": cond, "split": sp, "other": R1_OTHER, "n": len(eps),
                       **paired(by, R1_OTHER, eps)["viol"]})
    for t, p in zip(r1, holm([t["p"] for t in r1])):
        t["p_holm"] = p
        t["pass"] = bool(p < ALPHA and t["favours_ours"])
    r2 = []
    for cond in CONDS:
        for sp in splits:
            by = data.get(cond, {}).get(sp)
            if not by:
                continue
            for o in R2_OTHERS:
                eps = sorted(set(by[OURS]) & set(by[o]))
                r2.append({"cond": cond, "split": sp, "other": o, **paired(by, o, eps)["lost_progress"]})
    for t, p in zip(r2, holm([t["p"] for t in r2])):
        t["p_holm"] = p
        t["pass"] = bool(p < ALPHA and t["favours_ours"])
    res["R1"], res["R2"] = r1, r2
    res["R1_all_pass"] = bool(r1) and len(r1) == 3 * len(splits) and all(t["pass"] for t in r1)
    res["R2_all_pass"] = bool(r2) and len(r2) == 9 * len(splits) and all(t["pass"] for t in r2)
    res["D2_vs_global"] = {cond: {sp: paired(by, D2_OTHER, sorted(set(by[OURS]) & set(by[D2_OTHER])))
                                  for sp, by in data[cond].items() if D2_OTHER in by and OURS in by}
                           for cond in data}
    if "E0" in data:
        d1 = {}
        for cond in CONDS:
            for sp in splits:
                if sp not in data.get(cond, {}):
                    continue
                for m in data[cond][sp]:
                    if m not in data["E0"].get(sp, {}):
                        continue
                    a, b = res["conditions"]["E0"][sp][m], res["conditions"][cond][sp][m]
                    d1.setdefault(cond, {}).setdefault(sp, {})[m] = {
                        "n_viol_E0": a["n_viol_dsafe"], "n_viol": b["n_viol_dsafe"],
                        "lost_mean_E0": a["lost_progress_mean_m"], "lost_mean": b["lost_progress_mean_m"],
                        "min_dist_median_E0": a["min_dist_median_m"], "min_dist_median": b["min_dist_median_m"]}
        res["D1_change_from_E0"] = d1
    sb = {}
    for cond in CONDS:
        for sp, by in data.get(cond, {}).items():
            if OURS not in by or "ref_speed_ms" not in next(iter(by[OURS].values())):
                continue
            for band, f in (("lt4kn", lambda v: v < SLOW_KN * KN), ("ge4kn", lambda v: v >= SLOW_KN * KN)):
                eps = [e for e, r in by[OURS].items() if f(r["ref_speed_ms"])]
                sb.setdefault(cond, {}).setdefault(sp, {})[band] = {
                    "n": len(eps), **{m: int(sum(by[m][e]["viol_dsafe"] for e in eps if e in by[m])) for m in by}}
    res["speed_band_viol_counts"] = sb
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "executing_ship_analysis.json").write_text(json.dumps(res, indent=1, default=float))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-e0", default=None, help="run directory of E0; only the regression check")
    ap.add_argument("--runs", nargs="*", default=[], help="COND=run_dir, COND in E0..E3")
    ap.add_argument("--out", default="runs/executing_ship")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), help="evaluation splits")
    ap.add_argument("--reference", default="runs/batch", help="main batch run, reference for the E0 check")
    a = ap.parse_args()
    if a.check_e0:
        rep = check_e0(a.check_e0, a.reference, a.splits)
        print(json.dumps(rep, indent=1, default=str))
        Path(a.check_e0, "E0_regression.json").write_text(json.dumps(rep, indent=1, default=str))
        sys.exit(0 if rep["pass"] else 1)
    runs = dict(s.split("=", 1) for s in a.runs)
    res = analyse(runs, a.out, a.splits, a.reference)
    if "E0_regression" in res:
        print("E0 regression pass:", res["E0_regression"]["pass"])
    for t in res["R1"]:
        print(f"R1 {t['cond']} {t['split']:8s} ours_only={t['ours_only']:4d} other_only={t['other_only']:4d} "
              f"p={t['p']:.3g} p_holm={t['p_holm']:.3g} pass={t['pass']}")
    for t in res["R2"]:
        print(f"R2 {t['cond']} {t['split']:8s} vs {t['other']:24s} mean_diff={t['mean_diff']:8.1f} m "
              f"p={t['p']:.3g} p_holm={t['p_holm']:.3g} pass={t['pass']}")
    print("R1 all pass:", res["R1_all_pass"], " R2 all pass:", res["R2_all_pass"])


if __name__ == "__main__":
    main()

"""Descriptive secondary tables: planning results by encounter group, in-loop coverage of the proposed regions,
detection time and head-on coverage per day.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.main_analysis import (LATE_START_S, OURS, PLAN_GROUPS, coverage_with_ci, mcnemar,
                                  paired_wilcoxon)

SPLITS = ("test", "xseason")
PLAN_METHODS = ("point_dsafe", "point_goodwin_domain", "gauss_uncal", "cp_global_adaptive", "cp_mondrian_fixed", OURS,
                "cp_mondrian_unionbound", "cp_mondrian_iso", "oracle_point_dsafe")
K0_REGIONS = ("cp_mondrian", "cp_mondrian_onset", "cp_global", "cp_mondrian_fixed", "gauss")


def _cov(frac, day, ship):
    c = coverage_with_ci(frac, day, ship)
    return {"n": c["n"], "cov": c["cov"], "ci_day": c["ci_day"], "ci_ship": c["ci_ship"]}


def planning_by_group(B):
    main = [r for r in B["rows"] if r["tcpa0_s"] >= LATE_START_S]
    by = {}
    for r in main:
        by.setdefault(r["method"], {})[r["episode"]] = r
    out = {}
    for g in PLAN_GROUPS:
        eps = sorted(e for e, r in by[OURS].items() if r["group"] == g)
        res = {"n": len(eps), "methods": {}, "paired": {}}
        for m in PLAN_METHODS:
            R = [by[m][e] for e in eps]
            res["methods"][m] = {
                "n_viol_dsafe": int(sum(r["viol_dsafe"] for r in R)),
                "viol_rate": float(np.mean([r["viol_dsafe"] for r in R])),
                "near_collision_rate": float(np.mean([r["min_dist_m"] < 185.2 for r in R])),
                "lost_mean_m": float(np.mean([r["lost_progress_m"] for r in R])),
                "lost_median_m": float(np.median([r["lost_progress_m"] for r in R]))}
        A = [by[OURS][e] for e in eps]
        P = [by["point_dsafe"][e] for e in eps]
        res["paired"]["vs_point_dsafe_viol"] = mcnemar([r["viol_dsafe"] for r in A], [r["viol_dsafe"] for r in P])
        for o in ("cp_global_adaptive", "cp_mondrian_fixed"):
            O = [by[o][e] for e in eps]
            res["paired"][f"vs_{o}_lost"] = paired_wilcoxon([r["lost_progress_m"] for r in A],
                                                            [r["lost_progress_m"] for r in O])
        out[g] = res
    return out, {e for e in by[OURS]}, {r["episode"]: r.get("tgt_ship", str(r["episode"])) for r in B["rows"]}


def _per_episode(cov, region, eps_keep, k_filter=None):
    per = {}
    for c in cov:
        name, ep, g, day, k = c[:5]
        if name != region or ep not in eps_keep or (k_filter is not None and k != k_filter):
            continue
        per.setdefault(ep, [day, g, []])[2].append(c[5:])
    return per


def _segments(per, ship_of, groups=True):
    eps = sorted(per)
    day = np.array([per[e][0] for e in eps]); grp = np.array([per[e][1] for e in eps])
    ship = np.array([ship_of[e] for e in eps])
    res = {}
    for j, seg in enumerate(("all", "near", "far")):
        frac = np.array([np.mean([h[j] for h in per[e][2]]) for e in eps])
        res[seg] = {"__all__": _cov(frac, day, ship)}
        if groups:
            for g in PLAN_GROUPS:
                m = grp == g
                if m.any():
                    res[seg][g] = _cov(frac[m], day[m], ship[m])
    return res


def detection_time(B, main_eps, ship_of):
    cov = B["coverage"]
    out = {"k0": {}, "all_windows": {}}
    for reg in K0_REGIONS:
        out["k0"][reg] = _segments(_per_episode(cov, reg, main_eps, k_filter=0), ship_of)
    for reg in ("cp_mondrian", "cp_mondrian_onset"):
        out["all_windows"][reg] = _segments(_per_episode(cov, reg, main_eps), ship_of)
    return out


def ho_per_day(npz_path, n_near):
    z = np.load(npz_path, allow_pickle=False)
    ho = z["group"] == "HO"
    day = z["day"][ho]
    out = {"days": [], "homogeneity": {}}
    ins = {m: z[f"glstm/{m}/inside"][ho] for m in ("mondrian_tube_adaptive", "global_tube_adaptive")}
    seg = {m: {"near": v[:, :n_near].all(1), "far": v[:, n_near:].all(1)} for m, v in ins.items()}
    for d in sorted(set(day.tolist())):
        m = day == d
        row = {"day": dt.date.fromordinal(int(d)).isoformat(), "n": int(m.sum())}
        for meth, s in seg.items():
            for k, hit in s.items():
                row[f"{meth}/{k}"] = float(hit[m].mean())
        out["days"].append(row)
    for meth, s in seg.items():
        for k, hit in s.items():
            tab = np.array([[hit[day == d].sum(), (~hit[day == d]).sum()] for d in sorted(set(day.tolist()))])
            chi2, p, dof, _ = chi2_contingency(tab)
            vals = tab[:, 0] / tab.sum(1)
            out["homogeneity"][f"{meth}/{k}"] = {"chi2": float(chi2), "dof": int(dof), "p": float(p),
                                                 "min": float(vals.min()), "max": float(vals.max()),
                                                 "pooled": float(hit.mean())}
    return out


def _ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def markdown(res):
    L = ["# Secondary tables (descriptive)\n"]
    for sp, r in res.items():
        L.append(f"## {sp}\n\n### 1. planning by group (main stratum)\n")
        L.append("| group | n | method | d_safe entries (rate) | near-collision | lost mean / median |\n|---|---|---|---|---|---|")
        for g, v in r["by_group"].items():
            for m, s in v["methods"].items():
                L.append(f"| {g} | {v['n']} | {m} | {s['n_viol_dsafe']} ({s['viol_rate']:.3f}) | {s['near_collision_rate']:.4f} | "
                         f"{s['lost_mean_m']:.0f} / {s['lost_median_m']:.0f} m |")
        L.append("\n| group | ours vs point: ours only / point only, p | vs global: mean diff, p | vs fixed: mean diff, p |"
                 " ours in-loop near [day CI] | ours in-loop far [day CI] |\n|---|---|---|---|---|---|")
        il = r["inloop_ours"]
        for g, v in r["by_group"].items():
            p0, p1, p2 = (v["paired"][k] for k in ("vs_point_dsafe_viol", "vs_cp_global_adaptive_lost", "vs_cp_mondrian_fixed_lost"))
            L.append(f"| {g} | {p0['ours_only']} / {p0['other_only']}, {p0['p']:.3g} | {p1['mean_diff']:.1f} m, {p1['p']:.3g} | "
                     f"{p2['mean_diff']:.1f} m, {p2['p']:.3g} | {il['near'][g]['cov']:.3f} {_ci(il['near'][g]['ci_day'])} | "
                     f"{il['far'][g]['cov']:.3f} {_ci(il['far'][g]['ci_day'])} |")
        L.append("\n### 2. detection-time windows (in-loop, k = 0, one window per encounter)\n")
        L.append("| region | group | near [day CI] | far [day CI] | whole 10 min |\n|---|---|---|---|---|")
        for reg, s in r["detection_time"]["k0"].items():
            for g in ("__all__",) + PLAN_GROUPS:
                if g in s["near"]:
                    L.append(f"| {reg} | {g} | {s['near'][g]['cov']:.3f} {_ci(s['near'][g]['ci_day'])} | "
                             f"{s['far'][g]['cov']:.3f} {_ci(s['far'][g]['ci_day'])} | {s['all'][g]['cov']:.3f} |")
        L.append("\nall windows (episode-weighted), ours vs onset-calibrated region:\n")
        L.append("| region | group | near [day CI] | far [day CI] |\n|---|---|---|---|")
        for reg, s in r["detection_time"]["all_windows"].items():
            for g in ("__all__",) + PLAN_GROUPS:
                if g in s["near"]:
                    L.append(f"| {reg} | {g} | {s['near'][g]['cov']:.3f} {_ci(s['near'][g]['ci_day'])} | "
                             f"{s['far'][g]['cov']:.3f} {_ci(s['far'][g]['ci_day'])} |")
        L.append("\n### 3. head-on group coverage per day (region level)\n")
        L.append("| day | n | ours near | ours far | global near | global far |\n|---|---|---|---|---|---|")
        for d in r["ho_per_day"]["days"]:
            L.append(f"| {d['day']} | {d['n']} | {d['mondrian_tube_adaptive/near']:.3f} | {d['mondrian_tube_adaptive/far']:.3f} | "
                     f"{d['global_tube_adaptive/near']:.3f} | {d['global_tube_adaptive/far']:.3f} |")
        L.append("\n| series | pooled | min..max over days | chi-square homogeneity (dof), p |\n|---|---|---|---|")
        for k, h in r["ho_per_day"]["homogeneity"].items():
            L.append(f"| {k} | {h['pooled']:.3f} | {h['min']:.3f}..{h['max']:.3f} | {h['chi2']:.1f} ({h['dof']}), {h['p']:.3g} |")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="runs/batch")
    ap.add_argument("--region", default="runs/region_eval")
    ap.add_argument("--out", default="runs/secondary_tables")
    a = ap.parse_args()
    J = json.load(open(Path(a.batch) / "batch.json"))
    n_near = json.load(open(Path(a.region) / "region_eval_report.json"))["meta"]["split"][0]
    res = {}
    for sp in SPLITS:
        B = J["results"][sp]
        by_group, main_eps, ship_of = planning_by_group(B)
        res[sp] = {"by_group": by_group,
                   "inloop_ours": _segments(_per_episode(B["coverage"], "cp_mondrian", main_eps), ship_of),
                   "detection_time": detection_time(B, main_eps, ship_of),
                   "ho_per_day": ho_per_day(Path(a.region) / f"per_sample_{sp}.npz", n_near)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "secondary_tables.json", "w"), indent=1)
    (out / "secondary_tables.md").write_text(markdown(res))
    print(f"written {out}/secondary_tables.md and .json")


if __name__ == "__main__":
    main()

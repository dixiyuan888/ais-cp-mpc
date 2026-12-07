"""Hypotheses H1-H5: coverage, region size and closed-loop tests with day- and ship-block bootstrap intervals,
Holm correction, safety-detour trade-off and sensitivity summaries.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

ALPHA = 0.05
LEVEL = 1 - ALPHA
REGION_GROUPS = ("HO", "CR_standon", "CR_giveway", "OT_overtaken", "OT_overtaking", "PASS")
PLAN_GROUPS = ("CR_standon", "HO", "OT_overtaken", "PASS")
OURS = "cp_mondrian_adaptive"
LATE_START_S = 300.0
COV_REGION = {"cp_mondrian_adaptive": "cp_mondrian", "cp_global_adaptive": "cp_global",
              "cp_mondrian_fixed": "cp_mondrian_fixed", "cp_mondrian_unionbound": "cp_mondrian_unionbound",
              "cp_mondrian_iso": "cp_mondrian_iso", "gauss_uncal": "gauss", "gmm_band_uncal": "gmm_band"}
FAMILY = [("H3_1", "point_dsafe", "viol"), ("H3_2", "cp_global_adaptive", "lost"),
          ("H3_2", "cp_mondrian_fixed", "lost"), ("H5_plan", "cp_mondrian_unionbound", "lost"),
          ("H5_plan", "cp_mondrian_iso", "lost")]


def block_bootstrap(blocks, stat, reps=2000, seed=0, level=0.95):
    labels, inv = np.unique(np.asarray(blocks), return_inverse=True)
    members = [np.flatnonzero(inv == j) for j in range(len(labels))]
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for r in range(reps):
        pick = rng.integers(0, len(labels), len(labels))
        out[r] = stat(np.concatenate([members[j] for j in pick]))
    lo, hi = np.nanquantile(out, [(1 - level) / 2, (1 + level) / 2])
    return [float(lo), float(hi)]


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def mcnemar(a_bad, b_bad):
    a_bad, b_bad = np.asarray(a_bad, bool), np.asarray(b_bad, bool)
    b, c = int((a_bad & ~b_bad).sum()), int((~a_bad & b_bad).sum())
    return {"ours_only": b, "other_only": c, "p": float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0,
            "favours_ours": c > b}


def paired_wilcoxon(x_ours, x_other):
    d = np.asarray(x_ours, float) - np.asarray(x_other, float)
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {"n": int(len(d)), "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
            "frac_ours_lower": float(np.mean(d < -1)), "frac_ours_higher": float(np.mean(d > 1)), "p": p,
            "favours_ours": float(d.mean()) < 0}


def coverage_with_ci(hit, day, ship):
    hit = np.asarray(hit, float)
    st = lambda idx: hit[idx].mean()
    return {"n": int(len(hit)), "cov": float(hit.mean()), "ci_day": block_bootstrap(day, st),
            "ci_ship": block_bootstrap(ship, st, seed=1)}


def ratio_with_ci(a, b, day, ship):
    a, b = np.asarray(a, float), np.asarray(b, float)
    st = lambda idx: a[idx].mean() / b[idx].mean()
    out = {"ratio": float(st(np.arange(len(a)))), "ci_day": block_bootstrap(day, st),
           "ci_ship": block_bootstrap(ship, st, seed=1), "inf_frac_b": float(np.mean(~np.isfinite(b)))}
    fin = np.isfinite(b)
    if not fin.all():
        out["finite_only"] = ratio_with_ci(a[fin], b[fin], np.asarray(day)[fin], np.asarray(ship)[fin])
    return out


def median_ratio_with_ci(a, b, day, ship):
    a, b = np.asarray(a, float), np.asarray(b, float)
    st = lambda idx: np.median(a[idx]) / np.median(b[idx])
    return {"ratio": float(st(np.arange(len(a)))), "ci_day": block_bootstrap(day, st),
            "ci_ship": block_bootstrap(ship, st, seed=1), "frac_windows_a_smaller": float(np.mean(a < b))}


def region_analysis(region_dir, split):
    z = np.load(Path(region_dir) / f"per_sample_{split}.npz", allow_pickle=False)
    meta = json.load(open(Path(region_dir) / "region_eval_report.json"))["meta"]
    tsplit = meta.get("split")
    day, grp, ship = z["day"], z["group"], z["tgt_ship"]
    out = {"n": int(len(day)), "design_split": tsplit}

    def per_group(key, joint=True, seg=None):
        ins = z[f"{key}/inside"]
        if seg == "near":
            ins = ins[:, :tsplit[0]]
        elif seg == "far":
            ins = ins[:, tsplit[0]:]
        res = {}
        for g in ("__all__",) + REGION_GROUPS:
            m = np.ones(len(grp), bool) if g == "__all__" else grp == g
            if not m.any():
                continue
            if joint:
                res[g] = coverage_with_ci(ins[m].all(1), day[m], ship[m])
            else:
                sub = ins[m]
                stat = lambda idx, sub=sub: sub[idx].mean(0).min()
                res[g] = {"n": int(m.sum()), "cov": float(sub.mean(0).min()),
                          "ci_day": block_bootstrap(day[m], stat), "ci_ship": block_bootstrap(ship[m], stat, seed=1)}
        return res

    valid_all = lambda res, lv=LEVEL: all(v["ci_day"][1] >= lv for g, v in res.items() if g != "__all__")
    some_below = lambda res, lv=LEVEL: any(v["ci_day"][1] < lv for g, v in res.items() if g != "__all__")
    g_tube, m_tube = per_group("glstm/global_tube_adaptive"), per_group("glstm/mondrian_tube_adaptive")
    if tsplit:
        lv_far = 1 - tsplit[1]
        seg = {m: {s_: per_group(f"glstm/{m}", seg=s_) for s_ in ("near", "far")}
               for m in ("global_tube_adaptive", "mondrian_tube_adaptive")}
        g_below = some_below(seg["global_tube_adaptive"]["near"]) or some_below(seg["global_tube_adaptive"]["far"], lv_far)
        m_valid = valid_all(seg["mondrian_tube_adaptive"]["near"]) and valid_all(seg["mondrian_tube_adaptive"]["far"], lv_far)
    else:
        seg, g_below, m_valid = None, some_below(g_tube), valid_all(m_tube)
    out["H1"] = {"global_tube_adaptive": g_tube, "mondrian_tube_adaptive": m_tube, "segments": seg,
                 "global_below_in_some_group": g_below, "mondrian_valid_in_every_group": m_valid,
                 "secondary_perstep": {"global_perstep": per_group("glstm/global_perstep", joint=False),
                                       "mondrian_perstep": per_group("glstm/mondrian_perstep", joint=False)}}
    unc = {k: per_group(f"baseline/{k}") for k in ("gauss_bonferroni", "mcdropout_bonferroni", "gmm_band_bonferroni")}
    area = lambda key: z[f"{key}/area"]
    out["H2"] = {"uncalibrated": unc, "uncalibrated_below_in_some_group": {k: some_below(v) for k, v in unc.items()},
                 "area_ratio_ours_vs_fixed": ratio_with_ci(area("glstm/mondrian_tube_adaptive"),
                                                           area("glstm/mondrian_tube_aniso"), day, ship)}
    out["H2"]["ours_smaller_than_fixed"] = out["H2"]["area_ratio_ours_vs_fixed"]["ci_day"][1] < 1
    sec = {"median_ratio": median_ratio_with_ci(area("glstm/mondrian_tube_adaptive"),
                                                area("glstm/mondrian_tube_aniso"), day, ship)}
    if "glstm/mondrian_tube_adaptive/area_near" in z.files:
        sec["segments"] = {s_: ratio_with_ci(z[f"glstm/mondrian_tube_adaptive/area_{s_}"],
                                             z[f"glstm/mondrian_tube_aniso/area_{s_}"], day, ship)
                           for s_ in ("near", "far")}
    out["H2"]["secondary"] = sec
    h5 = {k: ratio_with_ci(area("glstm/mondrian_tube_adaptive"), area(f"glstm/{k}"), day, ship)
          for k in ("mondrian_unionbound", "mondrian_tube_iso")}
    out["H5_region"] = {"area_ratio": h5, "smaller": {k: v["ci_day"][1] < 1 for k, v in h5.items()},
                        "coverage": {k: per_group(f"glstm/{k}")["__all__"] for k in ("mondrian_unionbound", "mondrian_tube_iso")}}
    if "gtrans/mondrian_tube_adaptive/inside" in z.files:
        out["S8_transformer"] = {"global_tube_adaptive": per_group("gtrans/global_tube_adaptive"),
                                 "mondrian_tube_adaptive": per_group("gtrans/mondrian_tube_adaptive")}
    return out


def _rows_by_method(rows):
    by = {}
    for r in rows:
        by.setdefault(r["method"], {})[r["episode"]] = r
    return by


def inloop_coverage(cov, region, main_eps, ship_of):
    per = {}
    for c in cov:
        name, ep, g, day, k = c[:5]
        if name == region and ep in main_eps:
            per.setdefault(ep, [day, g, []])[2].append(c[5:])
    eps = sorted(per)
    day = np.array([per[e][0] for e in eps]); grp = np.array([per[e][1] for e in eps])
    ship = np.array([ship_of[e] for e in eps])
    width = len(per[eps[0]][2][0])
    res = {}
    for j, seg in enumerate(("all", "near", "far")[:width]):
        frac = np.array([np.mean([h[j] for h in per[e][2]]) for e in eps])
        key = "__all__" if seg == "all" else f"__{seg}__"
        res[key] = coverage_with_ci(frac, day, ship)
        if seg == "all":
            for g in PLAN_GROUPS:
                m = grp == g
                if m.any():
                    res[g] = coverage_with_ci(frac[m], day[m], ship[m])
    return res


def planning_analysis(batch_dir, split):
    J = json.load(open(Path(batch_dir) / "batch.json"))
    B, split_cfg = J["results"][split], J["meta"].get("split")
    rows = B["rows"]
    main = [r for r in rows if r["tcpa0_s"] >= LATE_START_S]
    by = _rows_by_method(main)
    eps = sorted(by[OURS])
    ship_of = {r["episode"]: r.get("tgt_ship", str(r["episode"])) for r in rows}
    main_eps = set(eps)
    out = {"n_main": len(eps), "n_late": B["n_late"]}
    cov = {m: inloop_coverage(B["coverage"], reg, main_eps, ship_of) for m, reg in COV_REGION.items() if m in by}
    if split_cfg:
        a_far = split_cfg[1] if isinstance(split_cfg, (list, tuple)) else split_cfg["alpha_far"]
        valid = {m: c["__near__"]["ci_day"][1] >= LEVEL and c["__far__"]["ci_day"][1] >= 1 - a_far
                 for m, c in cov.items()}
    else:
        valid = {m: c["__all__"]["ci_day"][1] >= LEVEL for m, c in cov.items()}
    out["design_split"] = split_cfg
    out["inloop_coverage"], out["coverage_valid"] = cov, valid
    tests = []
    for hyp, other, kind in FAMILY:
        if other not in by:
            continue
        A, Bm = [by[OURS][e] for e in eps], [by[other][e] for e in eps]
        t = (mcnemar([r["viol_dsafe"] for r in A], [r["viol_dsafe"] for r in Bm]) if kind == "viol" else
             paired_wilcoxon([r["lost_progress_m"] for r in A], [r["lost_progress_m"] for r in Bm]))
        tests.append({"hyp": hyp, "other": other, "kind": kind, **t})
    for t, p_adj in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = p_adj
        t["pass"] = bool(p_adj < ALPHA and t["favours_ours"])
    out["confirmatory"] = tests
    T = {(t["hyp"], t["other"]): t for t in tests}
    h31 = T.get(("H3_1", "point_dsafe"))
    h32_req = [o for o in ("cp_global_adaptive", "cp_mondrian_fixed") if valid.get(o)]
    out["H3_1"] = bool(h31 and h31["pass"])
    out["H3_2"] = bool(valid.get(OURS) and all(T[("H3_2", o)]["pass"] for o in h32_req))
    out["H3_2_detail"] = {"ours_valid": valid.get(OURS), "comparators_requiring_a_win": h32_req}
    out["H5_plan"] = bool(all(T[("H5_plan", o)]["pass"] for o in ("cp_mondrian_unionbound", "cp_mondrian_iso")
                              if ("H5_plan", o) in T))
    S = {m: {"n_viol_dsafe": int(sum(r["viol_dsafe"] for r in by[m].values())),
             "near_collision_rate": float(np.mean([r["min_dist_m"] < 185.2 for r in by[m].values()])),
             "lost_mean_m": float(np.mean([r["lost_progress_m"] for r in by[m].values()])),
             "lost_median_m": float(np.median([r["lost_progress_m"] for r in by[m].values()])),
             "emergency_rate": float(np.mean([r["emergency_steps"] > 0 for r in by[m].values()])),
             "rule_violation_rate": float(np.mean([r["rule_violation_steps"] > 0 for r in by[m].values()])),
             "bow_crossing_1nm_rate": float(np.mean([r["bow_crossing"] and r["bow_crossing_dist_m"] <= 1852
                                                     for r in by[m].values()]))} for m in by}
    out["secondary"] = S
    out["H3_3"] = {m: {**S[m], "inloop_cov": cov[m]["__all__"]["cov"]} for m in ("gauss_uncal", "gmm_band_uncal") if m in S}
    late = _rows_by_method([r for r in rows if r["tcpa0_s"] < LATE_START_S])
    out["late_stratum"] = {m: {"n": len(v), "n_viol_dsafe": int(sum(r["viol_dsafe"] for r in v.values()))}
                           for m, v in late.items()}
    return out


def _batch_summary(run_dir, split, methods):
    p = Path(run_dir) / "batch.json"
    if not p.exists():
        return None
    B = json.load(open(p))
    S = B["results"][split]["summary"]
    return {"options": {k: B["meta"].get(k) for k in ("alpha", "predictor", "window_seed", "planner_config")},
            **{m: {"n_viol_dsafe": S[m]["__main__"]["n_viol_dsafe"], "lost_mean_m": S[m]["__main__"]["lost_progress_mean_m"]}
               for m in methods if m in S}}


def tradeoff(batch_dir, a001, a010, split):
    main = _batch_summary(batch_dir, split, ["point_goodwin_domain_x0.5", "point_goodwin_domain",
                                             "point_goodwin_domain_x1.5", OURS, "point_dsafe", "oracle_point_dsafe"])
    pts = {k: main.get(k) for k in ("point_goodwin_domain_x0.5", "point_goodwin_domain", "point_goodwin_domain_x1.5",
                                    "point_dsafe", "oracle_point_dsafe")}
    pts["ours_alpha0.05"] = main.get(OURS)
    for tag, d in (("ours_alpha0.01", a001), ("ours_alpha0.10", a010)):
        s = _batch_summary(d, split, [OURS]) if d else None
        pts[tag] = s.get(OURS) if s else None
    return pts


def sensitivity(patterns, split):
    out = {}
    for pat in patterns or []:
        for d in sorted(glob.glob(pat)):
            s = _batch_summary(d, split, ["point_dsafe", "cp_global_adaptive", "cp_mondrian_fixed", OURS, "gauss_uncal"])
            if s:
                out[Path(d).name] = s
    return out


def _ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]"


def markdown(res):
    L = []
    for sp, r in res.items():
        R, P = r.get("region"), r.get("planning")
        L.append(f"## {sp}\n")
        if R:
            h1 = R["H1"]
            L.append(f"- H1 global tube below 1-alpha in some group: {h1['global_below_in_some_group']}; "
                     f"Mondrian tube valid in every group: {h1['mondrian_valid_in_every_group']}")
            L.append("  | group | global joint [day CI] | Mondrian joint [day CI] |\n  |---|---|---|")
            for g in ("__all__",) + REGION_GROUPS:
                a, b = h1["global_tube_adaptive"].get(g), h1["mondrian_tube_adaptive"].get(g)
                if a and b:
                    L.append(f"  | {g} | {a['cov']:.3f} [{a['ci_day'][0]:.3f}, {a['ci_day'][1]:.3f}] | "
                             f"{b['cov']:.3f} [{b['ci_day'][0]:.3f}, {b['ci_day'][1]:.3f}] |")
            if h1.get("segments"):
                L.append(f"  time split {R['design_split']}: per-group near / far segment coverage [day CI]")
                for g in ("__all__",) + REGION_GROUPS:
                    cells = []
                    for m in ("global_tube_adaptive", "mondrian_tube_adaptive"):
                        n_, f_ = h1["segments"][m]["near"].get(g), h1["segments"][m]["far"].get(g)
                        if n_ and f_:
                            cells.append(f"{m.split('_')[0]} near {n_['cov']:.3f} {_ci(n_['ci_day'])} far {f_['cov']:.3f} {_ci(f_['ci_day'])}")
                    L.append(f"  - {g}: " + "; ".join(cells))
            h2 = R["H2"]
            L.append(f"- H2 uncalibrated below in some group: {h2['uncalibrated_below_in_some_group']}; area ratio ours/fixed "
                     f"{h2['area_ratio_ours_vs_fixed']['ratio']:.3f} {_ci(h2['area_ratio_ours_vs_fixed']['ci_day'])} -> smaller: {h2['ours_smaller_than_fixed']}")
            sec = h2.get("secondary")
            if sec:
                mr = sec["median_ratio"]
                L.append(f"  H2 secondary (descriptive): median-area ratio ours/fixed {mr['ratio']:.3f} {_ci(mr['ci_day'])} "
                         f"(ship CI {_ci(mr['ci_ship'])}); ours smaller in {mr['frac_windows_a_smaller']:.1%} of windows")
                for s_, v in sec.get("segments", {}).items():
                    L.append(f"  H2 secondary: {s_} segment mean-area ratio {v['ratio']:.3f} {_ci(v['ci_day'])} (ship CI {_ci(v['ci_ship'])})")
            for k, v in R["H5_region"]["area_ratio"].items():
                fo = v.get("finite_only")
                L.append(f"- H5 region area ratio ours/{k}: {v['ratio']:.3f} {_ci(v['ci_day'])} (comparator infinite in {v['inf_frac_b']:.1%} of windows"
                         + (f"; finite windows only {fo['ratio']:.3f} {_ci(fo['ci_day'])})" if fo else ")"))
        if P:
            L.append(f"- planning: main stratum n = {P['n_main']}, late n = {P['n_late']}")
            L.append("  | test | comparator | statistic | p | p (Holm) | favours ours | pass |\n  |---|---|---|---|---|---|---|")
            for t in P["confirmatory"]:
                stat = (f"{t['ours_only']} vs {t['other_only']}" if t["kind"] == "viol" else f"mean diff {t['mean_diff']:.0f} m")
                L.append(f"  | {t['hyp']} | {t['other']} | {stat} | {t['p']:.3g} | {t['p_holm']:.3g} | {t['favours_ours']} | {t['pass']} |")
            L.append(f"- H3(1) {P['H3_1']}; H3(2) {P['H3_2']} ({P['H3_2_detail']}); H5 planning {P['H5_plan']}")
            L.append(f"  design split: {P.get('design_split')}")
            L.append("  | region | segment | in-loop coverage (per encounter) | day CI | ship CI | valid |\n  |---|---|---|---|---|---|")
            for m, c in P["inloop_coverage"].items():
                for seg in ("__all__", "__near__", "__far__"):
                    if seg in c:
                        a = c[seg]
                        v_ = "—" if (seg == "__all__" and P.get("design_split")) else P["coverage_valid"][m]
                        L.append(f"  | {m} | {seg.strip('_')} | {a['cov']:.3f} | {_ci(a['ci_day'])} | {_ci(a['ci_ship'])} | {v_} |")
        if r.get("tradeoff"):
            L.append("- H3(4) trade-off (d_safe entries, mean lost progress):")
            for k, v in r["tradeoff"].items():
                L.append(f"  - {k}: " + (f"{v['n_viol_dsafe']} / {v['lost_mean_m']:.0f} m" if v else "missing"))
        if r.get("sensitivity"):
            L.append("- sensitivity (d_safe entries / mean lost progress):")
            for name, s in r["sensitivity"].items():
                L.append(f"  - {name}: " + "; ".join(f"{m} {v['n_viol_dsafe']} / {v['lost_mean_m']:.0f} m"
                                                     for m, v in s.items() if m != "options"))
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--region", required=True); ap.add_argument("--batch", required=True)
    ap.add_argument("--sens-alpha001"); ap.add_argument("--sens-alpha010")
    ap.add_argument("--sens", nargs="*", help="glob patterns of sensitivity run folders")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = {}
    for sp in a.splits:
        res[sp] = {"region": region_analysis(a.region, sp), "planning": planning_analysis(a.batch, sp),
                   "tradeoff": tradeoff(a.batch, a.sens_alpha001, a.sens_alpha010, sp),
                   "sensitivity": sensitivity(a.sens, sp)}
    if len(a.splits) > 1:
        keys = lambda r: {"H1_global_below": r["region"]["H1"]["global_below_in_some_group"],
                          "H1_mondrian_valid": r["region"]["H1"]["mondrian_valid_in_every_group"],
                          "H2_smaller": r["region"]["H2"]["ours_smaller_than_fixed"],
                          "H3_1": r["planning"]["H3_1"], "H3_2": r["planning"]["H3_2"], "H5_plan": r["planning"]["H5_plan"]}
        first = keys(res[a.splits[0]])
        res["H4"] = {sp: {k: (v, v == first[k]) for k, v in keys(res[sp]).items()} for sp in a.splits[1:]}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "analysis.md").write_text(markdown({k: v for k, v in res.items() if k != "H4"}))
    print((out / "analysis.md").read_text())


if __name__ == "__main__":
    main()

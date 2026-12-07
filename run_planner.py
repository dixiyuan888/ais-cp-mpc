"""Closed-loop evaluation of the planners on the test and cross-season splits.

    python run_planner.py batch   --n-per-group 0 --workers 16 --out runs/batch
    python run_planner.py horizon --n-per-group 150 --workers 16 --out runs/horizon
"""
import argparse
import dataclasses
import datetime as dt
import hashlib
import itertools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ais_cp.analogue import AnalogueBand
from ais_cp.config import CFG, NM
from ais_cp.conformal import (AdaptiveTubeCP, GaussianEllipse, JointTubeCP, PerStepCP, SplitHorizon, concat_perstep,
                              coverage_report)
from ais_cp.episodes import Episodes, target_valid_steps, window_samples
from ais_cp.mmg import PlantSpec
from ais_cp.planner import PlannerConfig, SamplingMPC
from ais_cp.predictor import GaussianLSTMPredictor, GaussianTransformerPredictor
from ais_cp.replay import (in_loop_coverage_split, make_regions, oracle_predictions, precompute, run_episode,
                           target_steps)
from run_regions import ROLES, _days, day_of, load_split, split_of

H = CFG.history_steps
LATE_START_S = 300.0
OWN_GIVEWAY_GROUPS = ("CR_standon", "HO", "OT_overtaken", "PASS")
GOODWIN_DOMAIN_M = (0.85 * NM, 0.45 * NM, 0.70 * NM)
VALID_DAYS = dt.date(2025, 6, 26)
PREDICTORS = {"glstm": GaussianLSTMPredictor, "gtransformer": GaussianTransformerPredictor}


def _m(region, colregs=True, speeds=None, domain=None, preds="main"):
    return {"region": region, "colregs": colregs, "speeds": speeds, "domain": domain, "preds": preds}


METHODS = {
    "point_dsafe": _m("point"),
    "point_goodwin_domain": _m("point", domain=GOODWIN_DOMAIN_M),
    "point_goodwin_domain_x0.5": _m("point", domain=tuple(0.5 * r for r in GOODWIN_DOMAIN_M)),
    "point_goodwin_domain_x1.5": _m("point", domain=tuple(1.5 * r for r in GOODWIN_DOMAIN_M)),
    "gauss_uncal": _m("gauss"),
    "gmm_band_uncal": _m("gauss", preds="analogue"),
    "cp_mondrian_unionbound": _m("cp_mondrian_unionbound"),
    "cp_mondrian_iso": _m("cp_mondrian_iso"),
    "cp_global_adaptive": _m("cp_global"),
    "cp_mondrian_fixed": _m("cp_mondrian_fixed"),
    "cp_mondrian_adaptive": _m("cp_mondrian"),
    "cp_mondrian_adaptive_speed": _m("cp_mondrian", speeds=(1.0, 0.5)),
    "cp_mondrian_adaptive_onsetcal": _m("cp_mondrian_onset"),
    "cp_mondrian_adaptive_nocolregs": _m("cp_mondrian", colregs=False),
    "oracle_point_dsafe": _m("point", preds="oracle"),
}
OURS = "cp_mondrian_adaptive"
COVERAGE = {
    "gauss": ("gauss", "main"), "gmm_band": ("gauss", "analogue"),
    "cp_mondrian_unionbound": ("cp_mondrian_unionbound", "main"), "cp_mondrian_iso": ("cp_mondrian_iso", "main"),
    "cp_global": ("cp_global", "main"), "cp_mondrian_fixed": ("cp_mondrian_fixed", "main"),
    "cp_mondrian": ("cp_mondrian", "main"), "cp_mondrian_onset": ("cp_mondrian_onset", "main"),
    "cp_mondrian_quantonly": ("cp_mondrian_quantonly", "main"),
}


def _load_episodes(root, split):
    files = sorted(f for f in Path(root).glob("aisdk-*.npz") if split_of(day_of(f)) == split)
    return Episodes.concat([Episodes.load(f) for f in files]), files


class Roles:

    def __init__(self, a, F, mode, seed, subset=None):
        self.a, self.F, self.mode, self.seed, self.subset = a, F, mode, seed, subset
        self._cache = {}

    def windows(self, split):
        if split not in self._cache:
            ep, files = _load_episodes(self.a.episodes, split)
            if self.subset is not None:
                ep = ep.subset(self.subset(ep))
            w, k = window_samples(ep, self.F, mode=self.mode, seed=self.seed)
            self._cache[split] = (w, k, files)
        return self._cache[split]

    def role(self, name):
        w, k, _ = self.windows(name)
        return w, k

    def files(self):
        return [f for v in self._cache.values() for f in v[2]]


def _pack(predictor, w, F):
    mu, sig = predictor.predict_dist(w.hist)
    return mu[:, :F], sig[:, :F], w.fut[:, :F], w.hist[:, -1, 3], w.group


def _calibrate(sc, qu, alpha, split=None):
    if split:
        n, alpha_far = split
        cut = lambda p, s: (p[0][:, s], p[1][:, s], p[2][:, s], p[3], p[4])
        o1, _ = _calibrate(cut(sc, slice(0, n)), cut(qu, slice(0, n)), alpha)
        o2, _ = _calibrate(cut(sc, slice(n, None)), cut(qu, slice(n, None)), alpha_far)
        obj = {k: SplitHorizon(o1[k], o2[k], n) for k in ("ad_m", "ad_g", "ad_m_q", "fx_m", "iso")}
        obj["ub"] = concat_perstep(o1["ub"], o2["ub"])
        obj["ub_inf_groups"] = sorted(set(o1["ub_inf_groups"]) | set(o2["ub_inf_groups"]))
        obj["split"] = {"near_steps": n, "alpha_near": alpha, "alpha_far": alpha_far}
        return obj, _regions(obj, alpha)
    pooled = tuple(np.concatenate(x) for x in zip(sc, qu))
    mg = CFG.min_group_cal
    fit = lambda p, **kw: AdaptiveTubeCP(alpha, **kw).fit(p[0], p[2], p[3], p[1], p[4])
    tube = lambda **kw: JointTubeCP(alpha, min_group=mg, **kw).fit((sc[0], sc[2], sc[3], sc[4]), (qu[0], qu[2], qu[3], qu[4]))
    obj = {"ad_m": fit(pooled, min_group=mg), "ad_g": fit(pooled, mondrian=False), "ad_m_q": fit(qu, min_group=mg),
           "fx_m": tube(), "iso": tube(anisotropic=False),
           "ub": PerStepCP(alpha, union_bound=True, min_group=mg).fit(pooled[0], pooled[2], pooled[4])}
    obj["ub_inf_groups"] = sorted(str(g) for g, q in obj["ub"].q.items() if not np.all(np.isfinite(q)))
    return obj, _regions(obj, alpha)


def _regions(obj, alpha):
    ub = obj["ub"]
    ub_r = {g: (q if np.all(np.isfinite(q)) else ub.q["__all__"]) for g, q in ub.q.items()}
    regions = make_regions(alpha, obj["ad_m"], obj["ad_g"], obj["fx_m"])
    one = lambda M, s, g: tuple(x[0] for x in M.axes(s[None], np.array([g])))
    regions["cp_mondrian_quantonly"] = lambda s, g: one(obj["ad_m_q"], s, g)
    regions["cp_mondrian_iso"] = lambda s, g: tuple(x[0] for x in obj["iso"].axes(np.array([g])))
    regions["cp_mondrian_unionbound"] = lambda s, g: (ub_r.get(g, ub_r["__all__"]),) * 2
    return regions


def _qd(o):
    if isinstance(o, SplitHorizon):
        return {"near": _qd(o.near), "far": _qd(o.far)}
    return {str(k): float(v) for k, v in o.Q.items()}


def _cal_meta(obj, roles_k=None):
    out = {"Q_adaptive_mondrian": _qd(obj["ad_m"]), "Q_adaptive_mondrian_quantonly": _qd(obj["ad_m_q"]),
           "Q_adaptive_global": _qd(obj["ad_g"]), "Q_fixed_mondrian": _qd(obj["fx_m"]),
           "unionbound_infinite_groups_fallback_to_global": obj["ub_inf_groups"], "split": obj.get("split"),
           "fallback": obj["ad_m"].fallback + obj["fx_m"].fallback}
    if roles_k is not None:
        out["window_k"] = {r: {"n": int(len(k)), "mean": float(np.mean(k)), "frac_k0": float(np.mean(k == 0))}
                           for r, k in roles_k.items()}
    return out


def base_config(a, **kw):
    return PlannerConfig(d_safe=a.d_safe_nm * NM, min_alteration_deg=a.min_alteration_deg, nomoto_K=a.nomoto_k,
                         nomoto_T=a.nomoto_t, check_substeps=a.check_substeps, **kw)


def _split(a, F=CFG.horizon_steps):
    n = getattr(a, "split_near_steps", 0)
    return (n, a.alpha_far) if n and n < F else None


def setup(a, F=CFG.horizon_steps):
    proto = ROLES
    tr = load_split(a.samples, "train")
    val = _days(tr) >= VALID_DAYS
    P = PREDICTORS[a.predictor](F, epochs=a.epochs, dropout=0.1).fit(
        tr.hist[~val], tr.fut[~val], val=(tr.hist[val], tr.fut[val]))
    analogue = AnalogueBand().fit(tr.hist, tr.fut)
    roles, onset = Roles(a, F, a.cal_windows, a.window_seed), Roles(a, F, "onset", 0)
    (wsc, ksc), (wqu, kqu) = roles.role(proto["scale"]), roles.role(proto["quant"])
    obj, regions = _calibrate(_pack(P, wsc, F), _pack(P, wqu, F), a.alpha, _split(a, F))
    obj_on, reg_on = _calibrate(_pack(P, onset.role(proto["scale"])[0], F), _pack(P, onset.role(proto["quant"])[0], F),
                                a.alpha, _split(a, F))
    regions["cp_mondrian_onset"] = reg_on["cp_mondrian"]
    evals = {sp: _load_episodes(a.episodes, sp) for sp in proto["eval"]}
    files = roles.files() + [f for ep, fs in evals.values() for f in fs]
    meta = {"created_utc": dt.datetime.now(dt.UTC).isoformat(), "roles": proto, "predictor": a.predictor,
            "simulation": "own ship simulated (Nomoto + planner); target replayed from AIS, non-reactive",
            "planner_config": dataclasses.asdict(base_config(a)), "alpha": a.alpha, "late_start_s": LATE_START_S,
            "cal_windows": a.cal_windows, "window_seed": a.window_seed, "split": _split(a, F),
            **_cal_meta(obj, {"scale": ksc, "quant": kqu}), "onset_calibration": _cal_meta(obj_on),
            "predictor_history_last": P.history[-1],
            "episode_files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(set(files))}}
    return P, analogue, regions, evals, meta


_CTX = {}


def _work(task):
    name, i = task
    c = _CTX
    spec = c["methods"][name]
    cfg = c["cfg"] if spec["speeds"] is None else dataclasses.replace(c["cfg"], speed_factors=spec["speeds"])
    planner = SamplingMPC(cfg, colregs=spec["colregs"], domain=spec["domain"])
    plant = c["plant"].make(c["split"], i, cfg) if c.get("plant") is not None else None
    m = run_episode(c["ep"], i, c["preds"][spec["preds"]][i], c["Ls"][i], c["regions"][spec["region"]], planner,
                    keep_traj=c["keep"], plant=plant)
    m["method"] = name
    m["day"] = dt.datetime.fromtimestamp(float(c["ep"].t0[i]), dt.UTC).date().isoformat()
    m["tgt_ship"] = str(c["ep"].tgt_ship[i])
    return m


def _cov_work(task):
    cname, i = task
    c = _CTX
    rk, pk = c["coverage"][cname]
    day = dt.datetime.fromtimestamp(float(c["ep"].t0[i]), dt.UTC).date().isoformat()
    hits = in_loop_coverage_split(c["ep"], i, c["preds"][pk][i], c["Ls"][i], c["regions"][rk], c.get("split_n"))
    return [(cname, int(i), str(c["ep"].group[i]), day, k, *h) for k, h in enumerate(hits)]


def _progress(it, n, label, every=0.05):
    out, t0, nxt = [], time.time(), every
    for r in it:
        out.append(r)
        if len(out) / n >= nxt or len(out) == n:
            el = time.time() - t0
            print(f"[{label}] {len(out)}/{n} done, {el:.0f} s elapsed, ~{el / len(out) * (n - len(out)):.0f} s left",
                  flush=True)
            nxt += every
    return out


def run_methods(ep, idx, preds, Ls, regions, cfg, methods, coverage, keep_traj=False, workers=1, split_n=None,
                plant=None, split=None):
    _CTX.update(ep=ep, preds=preds, Ls=Ls, regions=regions, cfg=cfg, methods=methods, coverage=coverage, keep=keep_traj,
                split_n=split_n, plant=plant, split=split)
    tasks = [(name, int(i)) for name in methods for i in idx]
    ctasks = [(c, int(i)) for c in coverage for i in idx]
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            rows = _progress(pool.imap(_work, tasks, chunksize=4), len(tasks), "closed-loop runs")
            cov = list(itertools.chain.from_iterable(pool.map(_cov_work, ctasks, chunksize=8)))
    else:
        rows = _progress(map(_work, tasks), len(tasks), "closed-loop runs")
        cov = list(itertools.chain.from_iterable(_cov_work(t) for t in ctasks))
    return rows, cov


def _predictions(ep, idx, P, analogue, methods, coverage):
    preds, Ls = precompute(ep, idx, P)
    out = {"main": preds}
    if any(m["preds"] == "analogue" for m in methods.values()) or any(v[1] == "analogue" for v in coverage.values()):
        out["analogue"] = precompute(ep, idx, analogue)[0]
    if any(m["preds"] == "oracle" for m in methods.values()):
        out["oracle"] = oracle_predictions(ep, idx, Ls, P.F)
    return out, Ls


def _strata(r):
    return "__main__" if r["tcpa0_s"] >= LATE_START_S else "__late__"


def _stats(R):
    arr = lambda k: np.array([r[k] for r in R], float)
    cr = [r for r in R if r["group"] == "CR_standon"]
    return {
        "n": len(R),
        "n_viol_dsafe": int(arr("viol_dsafe").sum()),
        "viol_dsafe_rate": float(arr("viol_dsafe").mean()),
        "near_collision_rate_lt_185m": float((arr("min_dist_m") < 185.2).mean()),
        "min_dist_median_m": float(np.median(arr("min_dist_m"))),
        "min_dist_p05_m": float(np.quantile(arr("min_dist_m"), 0.05)),
        "lost_progress_median_m": float(np.median(arr("lost_progress_m"))),
        "lost_progress_mean_m": float(arr("lost_progress_m").mean()),
        "max_offset_median_deg": float(np.median(arr("max_abs_offset_deg"))),
        "acted_rate": float(arr("acted").mean()),
        "slowed_rate": float(arr("slowed").mean()),
        "emergency_episode_rate": float((arr("emergency_steps") > 0).mean()),
        "rule_violation_episode_rate": float((arr("rule_violation_steps") > 0).mean()),
        "rule_departure_episode_rate": float((arr("rule_departure_steps") > 0).mean()),
        "bow_crossing_within_1nm_rate": float(np.mean([r["bow_crossing"] and r["bow_crossing_dist_m"] <= 1852 for r in R])),
        "bow_crossing_within_1nm_rate_crossing": (float(np.mean([r["bow_crossing"] and r["bow_crossing_dist_m"] <= 1852
                                                                 for r in cr])) if cr else None),
        "plan_ms_mean": float(arr("plan_ms_mean").mean()),
    }


def _paired(rows, ours, other):
    from scipy.stats import binomtest, wilcoxon
    A = {r["episode"]: r for r in rows if r["method"] == ours and _strata(r) == "__main__"}
    B = {r["episode"]: r for r in rows if r["method"] == other and _strata(r) == "__main__"}
    e = sorted(set(A) & set(B))
    va, vb = np.array([A[i]["viol_dsafe"] for i in e]), np.array([B[i]["viol_dsafe"] for i in e])
    b, c = int((va & ~vb).sum()), int((~va & vb).sum())
    out = {"n": len(e), "viol_ours_only": b, "viol_other_only": c,
           "mcnemar_p": float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0}
    for k in ("min_dist_m", "lost_progress_m"):
        d = np.array([A[i][k] - B[i][k] for i in e])
        out[f"{k}_median_diff"] = float(np.median(d))
        out[f"{k}_mean_diff"] = float(np.mean(d))
        out[f"{k}_frac_ours_lower"] = float(np.mean(d < -1))
        out[f"{k}_frac_ours_higher"] = float(np.mean(d > 1))
        out[f"{k}_wilcoxon_p"] = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return out


def _day_block_ci(hits_by_day, reps=2000, seed=0, level=0.95):
    days = sorted(hits_by_day)
    k = np.array([sum(hits_by_day[d]) for d in days], float)
    n = np.array([len(hits_by_day[d]) for d in days], float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(days), (reps, len(days)))
    boot = k[pick].sum(1) / n[pick].sum(1)
    lo, hi = np.quantile(boot, [(1 - level) / 2, (1 + level) / 2])
    return [float(lo), float(hi)]


def summarise_coverage(cov, groups=OWN_GIVEWAY_GROUPS, main_eps=None):
    out = {}
    for rk in sorted({c[0] for c in cov}):
        V = [c for c in cov if c[0] == rk and (main_eps is None or c[1] in main_eps)]
        for g in ("__all__",) + tuple(groups):
            for ph, f in (("all", lambda k: True), ("k=0", lambda k: k == 0), ("k>=10", lambda k: k >= 10)):
                sel = [c for c in V if (g == "__all__" or c[2] == g) and f(c[4])]
                if not sel:
                    continue
                byday, per_ep = {}, {}
                for c in sel:
                    byday.setdefault(c[3], []).append(c[5])
                    per_ep.setdefault((c[3], c[1]), []).append(c[5])
                ep_day = {}
                for (d, _), h in per_ep.items():
                    ep_day.setdefault(d, []).append(float(np.mean(h)))
                rec = {"n_windows": len(sel), "n_episodes": len(per_ep),
                       "cov": float(np.mean([c[5] for c in sel])), "day_block_ci95": _day_block_ci(byday),
                       "cov_episode_weighted": float(np.mean([x for v in ep_day.values() for x in v])),
                       "day_block_ci95_episode_weighted": _day_block_ci(ep_day)}
                if ph == "all" and len(sel[0]) > 7:
                    for j, seg in ((6, "near"), (7, "far")):
                        pe = {}
                        for c in sel:
                            pe.setdefault((c[3], c[1]), []).append(c[j])
                        ed = {}
                        for (d, _), h in pe.items():
                            ed.setdefault(d, []).append(float(np.mean(h)))
                        rec[f"cov_{seg}_episode_weighted"] = float(np.mean([x for v in ed.values() for x in v]))
                        rec[f"day_block_ci95_{seg}_episode_weighted"] = _day_block_ci(ed)
                out.setdefault(rk, {})[f"{g}|{ph}"] = rec
    return out


def summarise(rows, cov, methods):
    out = {}
    for name in methods:
        Rm = [r for r in rows if r["method"] == name]
        for key in ("__main__", "__late__"):
            R = [r for r in Rm if _strata(r) == key]
            if R:
                out.setdefault(name, {})[key] = _stats(R)
        for g in OWN_GIVEWAY_GROUPS:
            R = [r for r in Rm if _strata(r) == "__main__" and r["group"] == g]
            if R:
                out[name][f"__main__|{g}"] = _stats(R)
    ref = [r for r in rows if r["method"] == next(iter(methods))]
    out["no_action_reference"] = {
        s: {"n": len(R), "viol_dsafe_rate": float(np.mean([r["ref_viol_dsafe"] for r in R])),
            "min_dist_median_m": float(np.median([r["ref_min_dist_m"] for r in R]))}
        for s in ("__main__", "__late__") for R in [[r for r in ref if _strata(r) == s]] if R}
    if OURS in methods:
        out["paired_vs_ours_main"] = {m: _paired(rows, OURS, m) for m in methods if m != OURS}
    main_eps = {r["episode"] for r in rows if _strata(r) == "__main__"}
    out["in_loop_joint_coverage_main"] = summarise_coverage(cov, main_eps=main_eps)
    return out


def _sample(ep, groups, pred_ok, n, rng):
    idx = []
    for g in groups:
        pool = [i for i in range(len(ep)) if ep.group[i] == g and pred_ok(i)]
        idx += pool if n == 0 or n >= len(pool) else sorted(rng.choice(pool, size=n, replace=False).tolist())
    return idx


def select_episodes(ep, horizon, n_main, n_late, seed):
    rng = np.random.default_rng(seed)
    L = {i: target_steps(ep, i) for i in range(len(ep))}
    main = _sample(ep, OWN_GIVEWAY_GROUPS, lambda i: L[i] >= horizon and ep.tcpa0[i] >= LATE_START_S, n_main, rng)
    late = [] if n_late < 0 else _sample(
        ep, OWN_GIVEWAY_GROUPS, lambda i: L[i] >= horizon and ep.tcpa0[i] < LATE_START_S, n_late, rng)
    return sorted(main), sorted(late)


def _methods(a):
    if not a.methods:
        return METHODS
    unknown = set(a.methods) - set(METHODS)
    assert not unknown, f"unknown methods {unknown}"
    return {m: METHODS[m] for m in METHODS if m in a.methods}


def _coverage(methods, regions):
    regs = {v["region"] for v in methods.values()}
    return {k: v for k, v in COVERAGE.items() if v[0] in regions and (v[0] in regs or k in ("cp_mondrian_onset",
            "cp_mondrian_quantonly")) and not (v[1] == "analogue" and "gmm_band_uncal" not in methods)}


def cmd_batch(a):
    plant = PlantSpec(a.plant, a.wind_ms, a.current_ms, a.env_seed) if a.plant else None
    P, analogue, regions, evals, meta = setup(a)
    cfg, methods = base_config(a), _methods(a)
    coverage = _coverage(methods, regions)
    results = {}
    for sp, (ep, _) in evals.items():
        main, late = select_episodes(ep, cfg.horizon_steps, a.n_per_group, a.late_per_group, a.seed)
        idx = main + late
        print(f"[{sp}] {len(main)} main-stratum + {len(late)} late-start episodes x {len(methods)} methods", flush=True)
        preds, Ls = _predictions(ep, idx, P, analogue, methods, coverage)
        rows, cov = run_methods(ep, idx, preds, Ls, regions, cfg, methods, coverage, workers=a.workers,
                                split_n=(_split(a) or (None,))[0], plant=plant, split=sp)
        S = summarise(rows, cov, methods)
        results[sp] = {"n_main": len(main), "n_late": len(late), "summary": S, "rows": rows, "coverage": cov}
        for name in methods:
            s = S[name]["__main__"]
            print(f"  {sp} {name:32s} viol={s['n_viol_dsafe']:4d} ({s['viol_dsafe_rate']:.3f}) "
                  f"lost_med={s['lost_progress_median_m']:.0f} emerg={s['emergency_episode_rate']:.2f} "
                  f"bow1nm={s['bow_crossing_within_1nm_rate']:.3f} ruleviol={s['rule_violation_episode_rate']:.3f}",
                  flush=True)
    meta.update(n_per_group=a.n_per_group, late_per_group=a.late_per_group, seed=a.seed, methods=list(methods),
                plant=plant.meta() if plant else None)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "batch.json").write_text(json.dumps({"meta": meta, "results": results}, indent=1, default=float))


HORIZON_METHODS = ("point_dsafe", "gauss_uncal", "cp_global_adaptive", "cp_mondrian_fixed", "cp_mondrian_adaptive")


def cmd_horizon(a):
    proto = ROLES
    Fmax = max(a.horizons)
    sub = lambda ep: target_valid_steps(ep) >= Fmax
    trE, trf = _load_episodes(a.episodes, "train")
    trE = trE.subset(sub(trE))
    w, _ = window_samples(trE, Fmax, mode="onset")
    val = _days(w) >= VALID_DAYS
    P = PREDICTORS[a.predictor](Fmax, epochs=a.epochs, dropout=0.1).fit(w.hist[~val], w.fut[~val],
                                                                          val=(w.hist[val], w.fut[val]))
    evals = {}
    for sp in proto["eval"]:
        ep, files = _load_episodes(a.episodes, sp)
        main, _ = select_episodes(ep, Fmax, a.n_per_group, -1, a.seed)
        preds_full, Ls = precompute(ep, main, P)
        evals[sp] = (ep, main, preds_full, Ls, files)
    meths = {m: METHODS[m] for m in HORIZON_METHODS}
    res, files_all, kmeta = {}, list(trf), {}
    for h in a.horizons:
        roles = Roles(a, h, a.cal_windows, a.window_seed, subset=sub)
        (wsc, ksc), (wqu, kqu) = roles.role(proto["scale"]), roles.role(proto["quant"])
        obj, regions = _calibrate(_pack(P, wsc, h), _pack(P, wqu, h), a.alpha, _split(a, h))
        res[str(h)] = {"calibration": _cal_meta(obj, {"scale": ksc, "quant": kqu})}
        for sp, (ep, main, preds_full, Ls, files) in evals.items():
            we = roles.windows(sp)[0]
            mu, sg, fut, hd, g = _pack(P, we, h)
            reg = {"mondrian_unionbound": obj["ub"].evaluate(mu, fut, g),
                   "mondrian_tube_iso": obj["iso"].evaluate(mu, fut, hd, g),
                   "mondrian_tube_aniso_fixed": obj["fx_m"].evaluate(mu, fut, hd, g),
                   "global_tube_adaptive": obj["ad_g"].evaluate(mu, fut, hd, sg, g),
                   "mondrian_tube_adaptive": obj["ad_m"].evaluate(mu, fut, hd, sg, g),
                   "mondrian_tube_adaptive_quantonly": obj["ad_m_q"].evaluate(mu, fut, hd, sg, g),
                   "gauss_bonferroni_uncal": GaussianEllipse(a.alpha, joint=True).evaluate(mu, fut, hd, sg)}
            region_level = {k: coverage_report(v["inside"], v["area"], g) for k, v in reg.items()}
            preds = {"main": {i: {"mu": p["mu"][:, :h], "sig": p["sig"][:, :h], "heading": p["heading"]}
                              for i, p in preds_full.items()}}
            cov_map = {k: COVERAGE[k] for k in ("gauss", "cp_global", "cp_mondrian_fixed", "cp_mondrian")}
            rows, cov = run_methods(ep, main, preds, Ls, regions, base_config(a, horizon_steps=h), meths, cov_map,
                                    workers=a.workers, split_n=(_split(a, h) or (None,))[0])
            S = summarise(rows, cov, meths)
            res[str(h)][sp] = {"region_level": region_level, "planner": S}
            print(f"--- {sp} horizon {h} steps ({h * CFG.resample_s / 60:.0f} min)", flush=True)
            for k, v in region_level.items():
                print(f"  region {k:34s} joint={v['__all__']['joint_cov']:.3f} HO={v['HO']['joint_cov']:.3f} "
                      f"area={v['__all__']['mean_area_m2'] / 1e6:.2f} km2 inf={v['__all__']['inf_area_frac']:.2f}")
            for m in meths:
                s = S[m]["__main__"]
                print(f"  plan {m:30s} viol={s['viol_dsafe_rate']:.3f} lost_med={s['lost_progress_median_m']:.0f} "
                      f"emerg={s['emergency_episode_rate']:.2f}", flush=True)
        files_all += roles.files()
    files_all += [f for v in evals.values() for f in v[4]]
    meta = {"created_utc": dt.datetime.now(dt.UTC).isoformat(), "roles": proto, "predictor": a.predictor,
            "Fmax": Fmax, "cal_windows": a.cal_windows, "window_seed": a.window_seed, "alpha": a.alpha,
            "split_near_steps": a.split_near_steps, "alpha_far": a.alpha_far, "check_substeps": a.check_substeps,
            "n_train": int((~val).sum()), "predictor_history_last": P.history[-1], "seed": a.seed,
            "n_per_group": a.n_per_group, "n_main": {sp: len(v[1]) for sp, v in evals.items()},
            "episode_files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(set(files_all))}}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "horizon.json").write_text(json.dumps({"meta": meta, "results": res}, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("batch", "horizon"):
        p = sub.add_parser(name)
        p.add_argument("--samples", default="data/samples"); p.add_argument("--episodes", default="data/episodes")
        p.add_argument("--out", required=True); p.add_argument("--epochs", type=int, default=30)
        p.add_argument("--workers", type=int, default=1)
        p.add_argument("--seed", type=int, default=0, help="episode sampling seed (only used when sampling)")
        p.add_argument("--cal-windows", choices=["random", "onset"], default="random",
                       help="calibration windows at a random replanning step of each encounter, or at its onset")
        p.add_argument("--window-seed", type=int, default=0, help="calibration-window seed")
        p.add_argument("--predictor", choices=sorted(PREDICTORS), default="glstm")
        p.add_argument("--alpha", type=float, default=CFG.alpha)
        p.add_argument("--d-safe-nm", type=float, default=CFG.d_safe_nm)
        p.add_argument("--min-alteration-deg", type=float, default=PlannerConfig.min_alteration_deg)
        p.add_argument("--nomoto-k", type=float, default=PlannerConfig.nomoto_K, help="own-ship Nomoto gain (1/s)")
        p.add_argument("--nomoto-t", type=float, default=PlannerConfig.nomoto_T, help="own-ship Nomoto time constant (s)")
        p.add_argument("--methods", nargs="*", default=None, help="subset of METHODS (default: all)")
        p.add_argument("--check-substeps", type=int, default=15,
                       help="safety checks per 30 s step (15 = every 2 s)")
        p.add_argument("--split-near-steps", type=int, default=10,
                       help="near-segment length in steps (0 = no split)")
        p.add_argument("--alpha-far", type=float, default=0.5, help="far-segment miscoverage level")
        if name in ("batch", "horizon"):
            p.add_argument("--n-per-group", type=int, default=50, help="main-stratum episodes per group; 0 = all")
        if name == "batch":
            p.add_argument("--late-per-group", type=int, default=0, help="late-start episodes per group; 0 = all, -1 = none")
            p.add_argument("--plant", choices=["nomoto", "mmg_kvlcc2"], default=None,
                           help="executing own ship (default: none, i.e. the planner's Nomoto model called directly)")
            p.add_argument("--wind-ms", type=float, default=0.0, help="true wind speed (m/s)")
            p.add_argument("--current-ms", type=float, default=0.0, help="uniform current speed (m/s)")
            p.add_argument("--env-seed", type=int, default=0, help="wind and current direction seed")
        if name == "horizon":
            p.add_argument("--horizons", type=int, nargs="+", default=[10, 20, 30])
    a = ap.parse_args()
    {"batch": cmd_batch, "horizon": cmd_horizon}[a.cmd](a)


if __name__ == "__main__":
    main()

"""Data preparation and region-level evaluation.

    python run_regions.py preprocess  --raw data/raw --out data/tracks
    python run_regions.py encounters  --tracks data/tracks --out data/samples
    python run_regions.py episodes    --tracks data/tracks --samples data/samples --out data/episodes
    python run_regions.py region-eval --samples data/samples --episodes data/episodes --out runs/region_eval

region-eval trains the predictors on the training weeks, calibrates the regions on cal1 and cal2 and evaluates
them on the test and cross-season splits.
"""
import argparse
import datetime as dt
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ais_cp.config import CFG
from ais_cp.conformal import (AdaptiveTubeCP, GaussianEllipse, JointTubeCP, PerStepCP, SplitHorizon, concat_perstep,
                              coverage_report)
from ais_cp.encounters import Samples, extract
from ais_cp.preprocess import Tracks, process_day
from ais_cp.analogue import AnalogueBand
from ais_cp.predictor import ConstantVelocity, GaussianLSTMPredictor, GaussianTransformerPredictor, LSTMPredictor

SPLITS = {
    "train": ("2025-06-01", "2025-06-28"),
    "cal1": ("2025-06-29", "2025-07-05"),
    "cal2": ("2025-07-06", "2025-07-12"),
    "test": ("2025-07-13", "2025-07-26"),
    "xseason": ("2026-01-05", "2026-01-18"),
}
ROLES = {"scale": "cal1", "quant": "cal2", "eval": ["test", "xseason"]}


def day_of(path):
    return dt.date.fromisoformat(Path(path).stem.replace("aisdk-", ""))


def split_of(day):
    for k, (a, b) in SPLITS.items():
        if dt.date.fromisoformat(a) <= day <= dt.date.fromisoformat(b):
            return k
    return None


def cmd_preprocess(a):
    log = []
    for z in sorted(Path(a.raw).glob("aisdk-*.zip")):
        out = Path(a.out) / (z.stem + ".npz")
        if out.exists():
            continue
        t0 = time.time()
        path, info = process_day(z, a.out)
        info.update(file=z.name, size_bytes=z.stat().st_size, seconds=round(time.time() - t0, 1))
        log.append(info)
        print(json.dumps(info))
    Path(a.out, "preprocess_log.jsonl").open("a").write("".join(json.dumps(r) + "\n" for r in log))


def cmd_encounters(a):
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.tracks).glob("aisdk-*.npz")):
        d = day_of(f)
        s = extract(Tracks.load(f), enc_offset=(d - dt.date(2025, 1, 1)).days * 1_000_000)
        s.save(Path(a.out) / f.name)
        groups, counts = np.unique(s.group, return_counts=True)
        print(f.name, len(s), dict(zip(groups.tolist(), counts.tolist())))


def cmd_episodes(a):
    from ais_cp.encounters import extract_with_episodes
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.tracks).glob("aisdk-*.npz")):
        d = day_of(f)
        smp, ep = extract_with_episodes(Tracks.load(f), enc_offset=(d - dt.date(2025, 1, 1)).days * 1_000_000,
                                        replay_steps=a.replay_steps)
        old = Samples.load(Path(a.samples) / f.name)
        for k in Samples.__dataclass_fields__:
            assert np.array_equal(getattr(old, k), getattr(smp, k)), (f.name, k)
        assert np.array_equal(ep.enc_id, old.enc_id) and np.array_equal(ep.group, old.group)
        assert np.allclose(ep.tgt[:, :CFG.history_steps], old.hist) and np.allclose(ep.own[:, :CFG.history_steps], old.own_hist)
        ep.save(Path(a.out) / f.name)
        print(f.name, len(ep), "aligned with samples")


def cmd_encounters_variant(a):
    import dataclasses
    from ais_cp.encounters import extract_with_episodes
    cfg = dataclasses.replace(CFG, head_on_deg=a.head_on_deg)
    for d_ in (a.out_samples, a.out_episodes):
        Path(d_).mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.tracks).glob("aisdk-*.npz")):
        d = day_of(f)
        if split_of(d) not in a.splits:
            continue
        smp, ep = extract_with_episodes(Tracks.load(f), cfg, enc_offset=(d - dt.date(2025, 1, 1)).days * 1_000_000,
                                        replay_steps=a.replay_steps)
        smp.save(Path(a.out_samples) / f.name)
        ep.save(Path(a.out_episodes) / f.name)
        groups, counts = np.unique(smp.group, return_counts=True)
        print(f.name, len(smp), dict(zip(groups.tolist(), counts.tolist())), flush=True)


def load_split(samples_dir, name):
    parts = [Samples.load(f) for f in sorted(Path(samples_dir).glob("aisdk-*.npz")) if split_of(day_of(f)) == name]
    return Samples.concat(parts) if parts else None


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _days(s):
    return np.array([dt.datetime.fromtimestamp(t, dt.UTC).date() for t in s.t0])


def _cat(*packs):
    return tuple(np.concatenate(x) for x in zip(*packs))


def _ships(a, split, s):
    from ais_cp.episodes import Episodes
    files = sorted(f for f in Path(a.episodes).glob("aisdk-*.npz") if split_of(day_of(f)) == split)
    ep = Episodes.concat([Episodes.load(f) for f in files])
    assert np.array_equal(ep.enc_id, s.enc_id), f"episodes not aligned with {split} samples"
    return ep.tgt_ship.astype(str)


def cmd_region_eval(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    proto = ROLES
    needed = {"train", proto["scale"], proto["quant"], *proto["eval"]}
    D = {k: load_split(a.samples, k) for k in SPLITS if k in needed}
    window_k = {}
    if a.windows == "random":
        from ais_cp.episodes import Episodes, window_samples
        for k in needed - {"train"}:
            files = sorted(f for f in Path(a.episodes).glob("aisdk-*.npz") if split_of(day_of(f)) == k)
            D[k], kk = window_samples(Episodes.concat([Episodes.load(f) for f in files]), CFG.horizon_steps,
                                      mode="random", seed=a.window_seed)
            window_k[k] = {"mean": float(kk.mean()), "max": int(kk.max()), "frac_k0": float((kk == 0).mean())}
    counts = {k: dict(zip(*[x.tolist() for x in np.unique(v.group, return_counts=True)])) for k, v in D.items()}
    R = {"scale": D[proto["scale"]], "quant": D[proto["quant"]]}
    R.update({k: D[k] for k in proto["eval"]})
    role_counts = {k: dict(zip(*[x.tolist() for x in np.unique(v.group, return_counts=True)])) for k, v in R.items()}
    print("role group counts:", json.dumps(role_counts, indent=1))
    F = CFG.horizon_steps
    tr = D["train"]
    val_mask = _days(tr) >= dt.date(2025, 6, 26)
    trn, val = (tr.hist[~val_mask], tr.fut[~val_mask]), (tr.hist[val_mask], tr.fut[val_mask])
    lstm = LSTMPredictor(F, epochs=a.epochs).fit(*trn, val=val)
    glstm = GaussianLSTMPredictor(F, epochs=a.epochs, dropout=0.1).fit(*trn, val=val)
    gtrans = GaussianTransformerPredictor(F, epochs=a.epochs, dropout=0.1).fit(*trn, val=val)
    analogue = AnalogueBand().fit(tr.hist, tr.fut)
    predictors = {"cv": ConstantVelocity(CFG.resample_s).fit(), "lstm": lstm, "glstm": glstm, "gtrans": gtrans}
    GAUSSIAN = ("glstm", "gtrans")
    report = {"meta": {"created_utc": dt.datetime.now(dt.UTC).isoformat(), "python": sys.version,
                       "platform": platform.platform(), "config": {k: getattr(CFG, k) for k in
                       ("alpha", "resample_s", "history_steps", "horizon_steps", "head_on_deg",
                        "enc_range_nm", "enc_dcpa_nm", "enc_tcpa_max_s", "min_group_cal")},
                       "roles": proto, "splits": SPLITS,
                       "windows": a.windows, "window_seed": a.window_seed, "window_k": window_k,
                       "group_counts": counts, "role_group_counts": role_counts,
                       "lstm_history": lstm.history, "gaussian_lstm_history": glstm.history,
                       "gaussian_transformer_history": gtrans.history, "alpha": a.alpha,
                       "split": ([a.split_near_steps, a.alpha_far] if a.split_near_steps else None),
                       "sample_files": {f.name: sha256(f) for f in sorted(Path(a.samples).glob("aisdk-*.npz"))
                                        if split_of(day_of(f)) in needed}},
              "results": {}}
    per_sample = {k: {"day": np.array([d.toordinal() for d in _days(R[k])]), "group": R[k].group.astype(str),
                      "enc_id": R[k].enc_id, "tgt_ship": _ships(a, k, R[k])} for k in proto["eval"]}
    for pname, P in predictors.items():
        pk = {}
        for k, v in R.items():
            h = v.hist[:, -1, 3]
            if pname in GAUSSIAN:
                mu, sig = P.predict_dist(v.hist)
                pk[k] = (mu, v.fut, h, v.group, sig)
            else:
                pk[k] = (P.predict(v.hist, F), v.fut, h, v.group)
        q, s = pk["quant"], pk["scale"]
        sq = _cat(s[:4], q[:4])
        al = a.alpha
        mg = CFG.min_group_cal
        cut = lambda pkk, s_: tuple(x[:, s_] if np.ndim(x) >= 2 else x for x in pkk)
        tsplit = (a.split_near_steps, a.alpha_far) if a.split_near_steps and a.split_near_steps < F else None

        def joint(fit_one, perstep=False):
            if not tsplit:
                return fit_one(al, slice(None))
            n, af = tsplit
            near, far = fit_one(al, slice(0, n)), fit_one(af, slice(n, None))
            return concat_perstep(near, far) if perstep else SplitHorizon(near, far, n)
        ub = lambda pk_: lambda al_, s_: PerStepCP(al_, union_bound=True, min_group=mg).fit(*(cut(pk_, s_)[i] for i in (0, 1, 3)))
        jt = lambda **kw: lambda al_, s_: JointTubeCP(al_, min_group=mg, **kw).fit(cut(s[:4], s_), cut(q[:4], s_))
        methods = {
            "global_perstep": PerStepCP(al, mondrian=False).fit(sq[0], sq[1], sq[3]),
            "mondrian_perstep": PerStepCP(al, min_group=mg).fit(sq[0], sq[1], sq[3]),
            "mondrian_unionbound": joint(ub(sq), perstep=True),
            "mondrian_unionbound_quantonly": joint(ub(q[:4]), perstep=True),
            "global_tube_aniso": joint(jt(mondrian=False)),
            "mondrian_tube_aniso": joint(jt()),
            "mondrian_tube_iso": joint(jt(anisotropic=False)),
        }
        if pname in GAUSSIAN:
            ad = lambda t, **kw: lambda al_, s_: AdaptiveTubeCP(al_, **kw).fit(*(cut(t, s_)[i] for i in (0, 1, 2, 4, 3)))
            pooled = _cat(s, q)
            methods["global_tube_adaptive"] = joint(ad(pooled, mondrian=False))
            methods["mondrian_tube_adaptive"] = joint(ad(pooled, min_group=mg))
            methods["global_tube_adaptive_quantonly"] = joint(ad(q, mondrian=False))
            methods["mondrian_tube_adaptive_quantonly"] = joint(ad(q, min_group=mg))
        res = {}
        for split in proto["eval"]:
            p, f, h, g = pk[split][:4]
            res[split] = {"ade_m": float(np.hypot(*(p - f).transpose(2, 0, 1)).mean())}
            for mname, M in methods.items():
                base = M.near if isinstance(M, SplitHorizon) else M
                if isinstance(base, AdaptiveTubeCP):
                    ev = M.evaluate(p, f, h, pk[split][4], g)
                elif isinstance(base, JointTubeCP):
                    ev = M.evaluate(p, f, h, g)
                else:
                    ev = M.evaluate(p, f, g)
                per_sample[split][f"{pname}/{mname}/inside"] = ev["inside"]
                per_sample[split][f"{pname}/{mname}/area"] = ev["area"].mean(1).astype(np.float32)
                if tsplit:
                    per_sample[split][f"{pname}/{mname}/area_near"] = ev["area"][:, :tsplit[0]].mean(1).astype(np.float32)
                    per_sample[split][f"{pname}/{mname}/area_far"] = ev["area"][:, tsplit[0]:].mean(1).astype(np.float32)
                res[split][mname] = coverage_report(ev["inside"], ev["area"], g)
                res[split][mname]["fallback_groups"] = M.fallback
                if isinstance(M, SplitHorizon):
                    res[split][mname]["Q"] = {seg: {str(k): float(v) for k, v in o.Q.items()}
                                              for seg, o in (("near", M.near), ("far", M.far))}
                elif isinstance(M, (AdaptiveTubeCP, JointTubeCP)):
                    res[split][mname]["Q"] = {str(k): float(v) for k, v in M.Q.items()}
        report["results"][pname] = res
    gres = {}
    for split in proto["eval"]:
        v = R[split]
        h = v.hist[:, -1, 3]
        gres[split] = {}
        for tag, (mu, sig) in {"gauss": glstm.predict_dist(v.hist), "mcdropout": glstm.predict_mc(v.hist, T=30),
                               "gmm_band": analogue.predict_dist(v.hist)}.items():
            gres[split][f"{tag}_ade_m"] = float(np.hypot(*(mu - v.fut).transpose(2, 0, 1)).mean())
            for jname, joint in (("perstep", False), ("bonferroni", True)):
                ev = GaussianEllipse(a.alpha, joint=joint).evaluate(mu, v.fut, h, sig)
                per_sample[split][f"baseline/{tag}_{jname}/inside"] = ev["inside"]
                per_sample[split][f"baseline/{tag}_{jname}/area"] = ev["area"].mean(1).astype(np.float32)
                gres[split][f"{tag}_{jname}"] = coverage_report(ev["inside"], ev["area"], v.group)
    report["results"]["gaussian_baselines"] = gres
    (out / "region_eval_report.json").write_text(json.dumps(report, indent=1, default=float))
    for split, d in per_sample.items():
        np.savez_compressed(out / f"per_sample_{split}.npz", **d)
    print("written", out / "region_eval_report.json")


def _pfg(t):
    return t[0], t[1], t[3]


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preprocess"); p.add_argument("--raw", default="data/raw"); p.add_argument("--out", default="data/tracks")
    e = sub.add_parser("encounters"); e.add_argument("--tracks", default="data/tracks"); e.add_argument("--out", default="data/samples")
    r = sub.add_parser("region-eval"); r.add_argument("--samples", default="data/samples"); r.add_argument("--out", default="runs/region_eval")
    r.add_argument("--alpha", type=float, default=CFG.alpha)
    r.add_argument("--split-near-steps", type=int, default=10, help="near-segment length in steps (0 = no split)")
    r.add_argument("--alpha-far", type=float, default=0.5, help="far-segment miscoverage level")
    r.add_argument("--windows", choices=["onset", "random"], default="random",
                   help="calibration/evaluation windows: encounter onsets or one uniformly random replanning "
                        "step per encounter (needs --episodes)")
    r.add_argument("--episodes", default="data/episodes"); r.add_argument("--window-seed", type=int, default=0)
    r.add_argument("--epochs", type=int, default=30)
    ep = sub.add_parser("episodes"); ep.add_argument("--tracks", default="data/tracks")
    ep.add_argument("--samples", default="data/samples"); ep.add_argument("--out", default="data/episodes")
    ep.add_argument("--replay-steps", type=int, default=40)
    v = sub.add_parser("encounters-variant"); v.add_argument("--tracks", default="data/tracks")
    v.add_argument("--out-samples", required=True); v.add_argument("--out-episodes", required=True)
    v.add_argument("--head-on-deg", type=float, required=True); v.add_argument("--replay-steps", type=int, default=40)
    v.add_argument("--splits", nargs="+", required=True, choices=sorted(SPLITS))
    a = ap.parse_args()
    {"preprocess": cmd_preprocess, "encounters": cmd_encounters, "region-eval": cmd_region_eval,
     "episodes": cmd_episodes, "encounters-variant": cmd_encounters_variant}[a.cmd](a)


if __name__ == "__main__":
    main()

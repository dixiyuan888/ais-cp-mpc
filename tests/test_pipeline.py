"""Tests on synthetic data.

    python tests/test_pipeline.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ais_cp.config import CFG
from ais_cp.conformal import AdaptiveTubeCP, JointTubeCP, PerStepCP, coverage_report, split_quantile
from ais_cp.encounters import extract
from ais_cp.preprocess import Tracks, build_tracks, clean, read_day
from ais_cp.predictor import ConstantVelocity, LSTMPredictor
from make_fixture import write_fixture


def test_split_quantile():
    s = np.arange(1, 20)
    assert split_quantile(s, 0.05) == 19
    assert split_quantile(s[:10], 0.05) == np.inf
    print("ok split_quantile")


def test_preprocess_and_encounters(tmp):
    z = write_fixture(Path(tmp) / "aisdk-2025-06-01.zip")
    raw = read_day(z)
    assert set(raw["mmsi"].unique()) == {219000001 + i for i in range(6)} | {219000009, 219000010}, \
        "bbox/Class filter failed"
    tr = build_tracks(clean(raw))
    assert len(tr) == 8 and np.all(tr.t % CFG.resample_s == 0)
    assert len(tr.ship[0]) == 12 and "219000001" not in "".join(tr.ship), "MMSI not anonymised"
    tr.save(Path(tmp) / "tr.npz")
    tr2 = Tracks.load(Path(tmp) / "tr.npz")
    assert np.array_equal(tr2.offsets, tr.offsets)
    s = extract(tr)
    groups = sorted(s.group.tolist())
    assert groups == sorted(["CR_standon", "CR_giveway", "HO", "OT_overtaken", "OT_overtaking", "PASS"]), groups
    assert s.pass_side[s.group == "PASS"].tolist() == ["port"], s.pass_side
    for e in np.unique(s.enc_id):
        g = sorted(s.group[s.enc_id == e].tolist())
        assert g in (["CR_giveway", "CR_standon"], ["OT_overtaken", "OT_overtaking"], ["HO"], ["PASS"]), g
    assert s.hist.shape[1:] == (CFG.history_steps, 4) and s.fut.shape[1:] == (CFG.horizon_steps, 2)
    pred = ConstantVelocity(CFG.resample_s).predict(s.hist, CFG.horizon_steps)
    ade = np.hypot(*(pred - s.fut).transpose(2, 0, 1)).mean()
    assert ade < 50, f"constant-velocity ADE on straight synthetic tracks too large: {ade:.1f} m"
    print(f"ok preprocess+encounters: tracks={len(tr)} samples={len(s)} groups={groups} cv_ade={ade:.1f} m")


def _synthetic_errors(n, F, rng, groups):
    scale = {"HO": 3.0, "CR_standon": 1.0, "CR_giveway": 2.0}
    tau = np.arange(1, F + 1)
    g = rng.choice(groups, n)
    k = np.array([scale[x] for x in g])[:, None]
    along = rng.standard_t(3, (n, F)) * 20 * tau * k
    cross = rng.normal(0, 1, (n, F)) * 4 * tau * k
    hd = rng.uniform(0, 2 * np.pi, n)
    ex = along * np.sin(hd)[:, None] + cross * np.cos(hd)[:, None]
    ey = along * np.cos(hd)[:, None] - cross * np.sin(hd)[:, None]
    fut = np.stack([ex, ey], -1)
    return np.zeros_like(fut), fut, hd, g


def test_classify_pair_symmetry(seed=5, n=20000):
    from ais_cp.encounters import classify_pair
    rng = np.random.default_rng(seed)
    for _ in range(n):
        A = {"x": 0.0, "y": 0.0, "sog": rng.uniform(1, 10), "cog": rng.uniform(0, 2 * np.pi)}
        B = {"x": rng.uniform(-5000, 5000), "y": rng.uniform(-5000, 5000), "sog": rng.uniform(1, 10),
             "cog": rng.uniform(0, 2 * np.pi)}
        s1, ga, gb, side1 = classify_pair(A, B, CFG.head_on_deg)
        s2, gb2, ga2, side2 = classify_pair(B, A, CFG.head_on_deg)
        assert (s1, ga, gb, side1) == (s2, ga2, gb2, side2), (A, B, s1, s2)
    print(f"ok classify_pair symmetric on {n} random pairs")


def test_conformal(seed=1):
    rng = np.random.default_rng(seed)
    F, a = 20, 0.05
    G = ["HO", "CR_standon", "CR_giveway"]
    cal1, cal2, test = (_synthetic_errors(n, F, rng, G) for n in (3000, 3000, 20000))
    glob = PerStepCP(a, mondrian=False).fit(cal2[0], cal2[1], cal2[3])
    mond = PerStepCP(a, mondrian=True).fit(cal2[0], cal2[1], cal2[3])
    ub = PerStepCP(a, mondrian=True, union_bound=True).fit(cal2[0], cal2[1], cal2[3])
    tube = JointTubeCP(a, mondrian=True, anisotropic=True).fit(cal1, cal2)
    iso = JointTubeCP(a, mondrian=True, anisotropic=False).fit(cal1, cal2)
    r_glob = coverage_report(**glob.evaluate(test[0], test[1], test[3]), groups=test[3])
    r_mond = coverage_report(**mond.evaluate(test[0], test[1], test[3]), groups=test[3])
    r_ub = coverage_report(**ub.evaluate(test[0], test[1], test[3]), groups=test[3])
    r_tube = coverage_report(**tube.evaluate(*test), groups=test[3])
    r_iso = coverage_report(**iso.evaluate(*test), groups=test[3])
    tol = 0.01
    for g in G:
        assert r_mond[g]["mean_step_cov"] >= 1 - a - tol, ("mondrian per-step mean", g, r_mond[g])
        assert r_ub[g]["joint_cov"] >= 1 - a - tol, ("union-bound joint", g, r_ub[g])
        assert r_tube[g]["joint_cov"] >= 1 - a - 0.02, ("tube joint (single draw)", g, r_tube[g])
        assert r_tube[g]["mean_area_m2"] < r_ub[g]["mean_area_m2"], ("tube should be tighter here", g)
    assert r_glob["HO"]["mean_step_cov"] < 1 - a - tol, "global CP should under-cover the high-variance group here"
    print("ok conformal (synthetic, per group; step coverage shown as mean/min over horizon):")
    for g in G:
        print(f"  {g:11s} global step cov={r_glob[g]['mean_step_cov']:.3f}/{r_glob[g]['min_step_cov']:.3f}"
              f" | mondrian={r_mond[g]['mean_step_cov']:.3f}/{r_mond[g]['min_step_cov']:.3f}"
              f" | joint: union-bound={r_ub[g]['joint_cov']:.3f} tube={r_tube[g]['joint_cov']:.3f}"
              f" iso={r_iso[g]['joint_cov']:.3f} | area ratio tube/ub={r_tube[g]['mean_area_m2'] / r_ub[g]['mean_area_m2']:.2f}"
              f" iso/ub={r_iso[g]['mean_area_m2'] / r_ub[g]['mean_area_m2']:.2f}")


def test_tube_validity_over_seeds(reps=40, a=0.05):
    G = ["HO", "CR_standon", "CR_giveway"]
    cov = {g: [] for g in G}
    step = {g: [] for g in G}
    for s in range(reps):
        rng = np.random.default_rng(1000 + s)
        cal1, cal2, test = (_synthetic_errors(n, 20, rng, G) for n in (3000, 3000, 4000))
        r = coverage_report(**JointTubeCP(a).fit(cal1, cal2).evaluate(*test), groups=test[3])
        ev = PerStepCP(a).fit(cal2[0], cal2[1], cal2[3]).evaluate(test[0], test[1], test[3])
        for g in G:
            cov[g].append(r[g]["joint_cov"])
            step[g].append(ev["inside"][test[3] == g].mean(axis=0))
    for g in G:
        m, se = np.mean(cov[g]), np.std(cov[g]) / np.sqrt(reps)
        assert m >= 1 - a - 3 * se, ("tube joint", g, m, se)
        sm, sse = np.mean(step[g], axis=0), np.std(step[g], axis=0) / np.sqrt(reps)
        assert np.all(sm >= 1 - a - 3 * sse), ("mondrian per-step", g, sm.min())
    print("ok validity over seeds: tube joint " + ", ".join(f"{g}={np.mean(cov[g]):.4f}" for g in G)
          + " | mondrian worst step " + ", ".join(f"{g}={np.mean(step[g], axis=0).min():.4f}" for g in G))


def _hetero(n, F, rng, groups, informative=True):
    scale = {"HO": 3.0, "CR_standon": 1.0, "CR_giveway": 2.0}
    tau = np.arange(1, F + 1)
    g = rng.choice(groups, n)
    k = np.array([scale[x] for x in g])[:, None]
    u = np.exp(rng.normal(0, 0.6, n))[:, None]
    sa_true, sc_true = 20 * tau * k * u * np.sqrt(3.0), 4 * tau * k * u
    along = rng.standard_t(3, (n, F)) * 20 * tau * k * u
    cross = rng.normal(0, 1, (n, F)) * 4 * tau * k * u
    hd = rng.uniform(0, 2 * np.pi, n)
    ex = along * np.sin(hd)[:, None] + cross * np.cos(hd)[:, None]
    ey = along * np.cos(hd)[:, None] - cross * np.sin(hd)[:, None]
    fut = np.stack([ex, ey], -1)
    if informative:
        noise = np.exp(rng.normal(0, 0.2, (n, 1, 2)))
        sigma = np.stack([sa_true, sc_true], -1) * noise
    else:
        sigma = np.exp(rng.normal(np.log(50), 1.0, (n, F, 2)))
    return np.zeros_like(fut), fut, hd, g, sigma


def test_adaptive_tube_validity_over_seeds(reps=40, a=0.05):
    G = ["HO", "CR_standon", "CR_giveway"]
    cov = {(inf, g): [] for inf in (True, False) for g in G}
    area_ad, area_fx = [], []
    for s in range(reps):
        rng = np.random.default_rng(2000 + s)
        for inf in (True, False):
            cal1, cal2, test = (_hetero(n, 20, rng, G, informative=inf) for n in (3000, 3000, 4000))
            M = AdaptiveTubeCP(a).fit(cal2[0], cal2[1], cal2[2], cal2[4], cal2[3])
            ev = M.evaluate(test[0], test[1], test[2], test[4], test[3])
            r = coverage_report(ev["inside"], ev["area"], test[3])
            for g in G:
                cov[(inf, g)].append(r[g]["joint_cov"])
            if inf:
                fx = JointTubeCP(a).fit(cal1[:4], cal2[:4]).evaluate(*test[:4])
                area_ad.append(ev["area"].mean())
                area_fx.append(fx["area"].mean())
    for (inf, g), v in cov.items():
        m, se = np.mean(v), np.std(v) / np.sqrt(reps)
        assert m >= 1 - a - 3 * se, ("adaptive joint", inf, g, m, se)
        assert m <= 1 - a + 0.01, ("adaptive over-conservative", inf, g, m)
    ratio = np.mean(area_ad) / np.mean(area_fx)
    assert ratio < 0.9, ("adaptive not smaller with informative sigma", ratio)
    print("ok adaptive tube validity over seeds: joint " + ", ".join(
        f"{'inf' if inf else 'uninf'}-{g}={np.mean(v):.4f}" for (inf, g), v in cov.items())
          + f" | area adaptive/fixed = {ratio:.3f}")


def test_adaptive_tube_fallback_and_shapes(seed=7):
    rng = np.random.default_rng(seed)
    G = ["HO", "CR_standon", "CR_giveway"]
    cal = _hetero(2000, 20, rng, G)
    g = cal[3].copy()
    g[:30] = "PASS"
    M = AdaptiveTubeCP(0.05, min_group=50).fit(cal[0], cal[1], cal[2], cal[4], g)
    assert M.fallback == ["PASS"] and M.Q["PASS"] == M.Q["__all__"], M.fallback
    sa, sb = M.axes(cal[4][:5], g[:5])
    assert sa.shape == (5, 20) and np.all(sa > 0) and np.all(sb > 0)
    G0 = AdaptiveTubeCP(0.05, mondrian=False).fit(cal[0], cal[1], cal[2], cal[4], g)
    assert set(G0.Q) == {"__all__"} and np.allclose(G0.q_of(g[:3]), G0.Q["__all__"])
    print("ok adaptive tube fallback/shapes")


def test_ellipse_distance(seed=11):
    from ais_cp.planner import ellipse_distance
    rng = np.random.default_rng(seed)
    th = np.linspace(0, 2 * np.pi, 200001)
    worst = 0.0
    for _ in range(300):
        a, b = rng.uniform(5, 3000), rng.uniform(5, 3000)
        r = rng.uniform(1.05, 4.0)
        ang = rng.uniform(0, 2 * np.pi)
        u, v = r * a * np.cos(ang), r * b * np.sin(ang)
        brute = np.hypot(u - a * np.cos(th), v - b * np.sin(th)).min()
        worst = max(worst, abs(float(ellipse_distance(u, v, a, b)) - brute) / max(brute, 1.0))
    assert worst < 1e-4, worst
    assert ellipse_distance(0.5, 0.0, 2.0, 1.0) < 0
    a, b, d, t = 10.0, 1.0, 1.0, np.pi / 4
    n = np.array([b * np.cos(t), a * np.sin(t)]); n /= np.linalg.norm(n)
    q = np.array([a * np.cos(t), b * np.sin(t)]) + 0.9 * d * n
    assert abs(float(ellipse_distance(q[0], q[1], a, b)) - 0.9 * d) < 1e-6
    assert (q[0] / (a + d)) ** 2 + (q[1] / (b + d)) ** 2 > 1.0
    print(f"ok ellipse distance: max rel. error vs brute force {worst:.1e}; axis inflation shown non-conservative")


def test_ownship_and_rules():
    import math
    from ais_cp.planner import OwnState, PlannerConfig, allowed, simulate
    cfg = PlannerConfig()
    st = OwnState(0.0, 0.0, 0.0, 0.0, 6.0)
    pos, (x, y, psi, r, V) = simulate(st, [0.0], 600, cfg)
    assert np.allclose(pos[0, :, 0], 0, atol=1e-6) and abs(pos[0, -1, 1] - 3600) < 1e-6 and V[0] == 6.0
    pos, (x, y, psi, r, V) = simulate(st, [0.0], 600, cfg, V_cmd=[3.0])
    v_exp, V_slow = 3.0 + 3.0 * math.exp(-600 / cfg.speed_T), float(V[0])
    assert abs(V[0] - v_exp) < 0.02, (V[0], v_exp)
    y_exp = 3.0 * 600 + 3.0 * cfg.speed_T * (1 - math.exp(-600 / cfg.speed_T))
    assert abs(pos[0, -1, 1] - y_exp) < 10.0, (pos[0, -1, 1], y_exp)
    pos, (x, y, psi, r, V) = simulate(st, [math.radians(60)], 600, cfg, sample_every=cfg.dt)
    hd = np.degrees(np.arctan2(np.diff(pos[0, :, 0]), np.diff(pos[0, :, 1])))
    rate = np.abs(np.diff(hd)).max() / cfg.dt
    assert abs(math.degrees(psi[0]) - 60) < 1.0, math.degrees(psi[0])
    assert hd.max() < 62.0, hd.max()
    assert rate <= math.degrees(cfg.nomoto_K * math.radians(cfg.rudder_max_deg)) + 0.05, rate
    off = np.array(cfg.offsets_deg, float)
    a = allowed(off, "giveway_crossing", True, None, cfg)
    assert set(off[a]) == {0.0} | {o for o in off if o >= 15}
    assert set(off[allowed(off, "giveway_crossing", True, "stbd", cfg)]) == {o for o in off if o >= 15}
    assert set(off[allowed(off, "pass_stbd", True, None, cfg)]) == {0.0} | {o for o in off if o <= -15}
    assert allowed(off, "overtaking", True, "port", cfg).sum() == len([o for o in off if o <= -15])
    assert allowed(off, "head_on", False, "stbd", cfg).all()
    O, S = np.tile(off, 2), np.repeat([1.0, 0.5], len(off))
    a = allowed(O, "giveway_crossing", True, None, cfg, spd=S)
    assert a[(O == 0) & (S == 0.5)].all() and a[(O == 20) & (S == 0.5)].all() and not a[(O == -20)].any()
    a = allowed(O, "head_on", True, None, cfg, spd=S)
    assert not a[(O == 0) & (S == 0.5)].any() and a[(O == 0) & (S == 1.0)].all() and a[(O == 30) & (S == 0.5)].all()
    a = allowed(O, "overtaking", True, None, cfg, spd=S, slowed=True)
    assert not a[S == 1.0].any() and a[(O == 0) & (S == 0.5)].all()
    assert allowed(O, "head_on", False, None, cfg, spd=S, slowed=True).all()
    print(f"ok own ship (Nomoto + speed lag): 60 deg turn settles, max rate {rate:.2f} deg/s, speed "
          f"6->3 m/s reaches {V_slow:.2f} m/s in 10 min; COLREGs allowed sets incl. speed")


class _CVStub:
    def predict_dist(self, hist):
        from ais_cp.predictor import ConstantVelocity
        mu = ConstantVelocity(CFG.resample_s).predict(hist, CFG.horizon_steps)
        sig = np.ones(mu.shape) * np.array([60.0, 20.0])
        return mu, sig


def test_closed_loop_crossing():
    from ais_cp.episodes import Episodes
    from ais_cp.planner import PlannerConfig, SamplingMPC
    from ais_cp.replay import precompute, run_episode
    H, R, dtt, V = CFG.history_steps, 40, CFG.resample_s, 6.0
    k = np.arange(-(H - 1), R + 1)[None]
    t_cpa = 600.0
    own = np.stack([0 * k, V * dtt * k, V + 0 * k, 0 * k], -1).astype(float)
    tx = -V * (dtt * k - t_cpa) ; ty = V * t_cpa + 0 * k
    tgt = np.stack([tx, ty, V + 0 * k, np.full(k.shape, 1.5 * np.pi)], -1).astype(float)
    ep = Episodes(np.array(["CR_standon"]), np.array([1]), np.array([0]), np.array(["t"]), np.array(["o"]),
                  tgt, own, np.array([0.0]), np.array([t_cpa]), np.array([""]))
    preds, Ls = precompute(ep, [0], _CVStub())
    A60 = lambda sig, g: (2.0 * sig[:, 0], 2.0 * sig[:, 1])
    msg = []
    for cfg in (PlannerConfig(speed_factors=(1.0, 0.5)), PlannerConfig()):
        m = run_episode(ep, 0, preds[0], Ls[0], A60, SamplingMPC(cfg, colregs=True), keep_traj=True)
        assert m["ref_min_dist_m"] < 50 and m["ref_viol_dsafe"]
        assert m["min_dist_m"] >= cfg.d_safe * 0.95, m["min_dist_m"]
        assert m["emergency_steps"] == 0 and m["rule_violation_steps"] == 0
        log = m["traj"]["log"]
        assert all(s["offset_deg"] >= 0 for s in log if s["active"])
        assert not m["bow_crossing"], "own must not cross ahead of the stand-on target"
        first = next((j for j, s in enumerate(log) if s["active"] and s["speed_factor"] < 1), None)
        if first is not None:
            assert all(s["speed_factor"] < 1 for s in log[first:] if s["active"])
        if len(cfg.speed_factors) == 1:
            assert not m["slowed"] and abs(m["min_speed_ratio"] - 1) < 1e-9
        msg.append(f"speeds {cfg.speed_factors}: min dist {m['min_dist_m']:.0f} m, max offset "
                   f"{m['max_abs_offset_deg']:.0f} deg stbd, slowed {m['slowed']}, lost progress {m['lost_progress_m']:.0f} m")
    print(f"ok closed-loop crossing (no action {m['ref_min_dist_m']:.0f} m): " + "; ".join(msg))
    cfg = PlannerConfig(offsets_deg=(0,), speed_factors=(1.0, 0.5))
    m = run_episode(ep, 0, preds[0], Ls[0], A60, SamplingMPC(cfg, colregs=True), keep_traj=True)
    log = m["traj"]["log"]
    first = next(j for j, s in enumerate(log) if s["speed_factor"] < 1)
    assert m["slowed"] and m["emergency_steps"] == 0 and m["min_dist_m"] >= cfg.d_safe * 0.95, m
    assert all(s["speed_factor"] < 1 for s in log[first:] if s["active"]) and not m["bow_crossing"]
    print(f"ok closed-loop crossing, speed only: slows at step {first}, min dist {m['min_dist_m']:.0f} m, "
          f"min speed {m['min_speed_ratio']:.2f} of reference, lost progress {m['lost_progress_m']:.0f} m")


def test_gaussian_ellipse(seed=3):
    from ais_cp.conformal import GaussianEllipse
    rng = np.random.default_rng(seed)
    n, F = 50000, 20
    sig = np.stack([np.full((n, F), 80.0), np.full((n, F), 20.0)], -1)
    hd = rng.uniform(0, 2 * np.pi, n)
    ea, ec = rng.normal(0, 80, (n, F)), rng.normal(0, 20, (n, F))
    ex = ea * np.sin(hd)[:, None] + ec * np.cos(hd)[:, None]
    ey = ea * np.cos(hd)[:, None] - ec * np.sin(hd)[:, None]
    fut = np.stack([ex, ey], -1)
    ev = GaussianEllipse(0.05).evaluate(np.zeros_like(fut), fut, hd, sig)
    cov = ev["inside"].mean(0)
    assert np.all(np.abs(cov - 0.95) < 0.006), cov
    evj = GaussianEllipse(0.05, joint=True).evaluate(np.zeros_like(fut), fut, hd, sig)
    assert evj["inside"].all(1).mean() >= 0.95 - 0.006
    print(f"ok gaussian ellipse: per-step cov {cov.mean():.4f}, Bonferroni joint {evj['inside'].all(1).mean():.4f}")


def test_gaussian_lstm(seed=4):
    from ais_cp.predictor import GaussianLSTMPredictor
    rng = np.random.default_rng(seed)
    n, H, F, dt = 2000, CFG.history_steps, CFG.horizon_steps, CFG.resample_s
    sog = rng.uniform(3, 8, n); cog = rng.uniform(0, 2 * np.pi, n)
    t = np.arange(-H + 1, F + 1) * dt
    c = cog[:, None] + rng.normal(0, 0.002, n)[:, None] * t[None]
    x = np.cumsum(sog[:, None] * np.sin(c) * dt, 1); y = np.cumsum(sog[:, None] * np.cos(c) * dt, 1)
    hist = np.stack([x[:, :H], y[:, :H], np.repeat(sog[:, None], H, 1), np.mod(c[:, :H], 2 * np.pi)], -1)
    fut = np.stack([x[:, H:], y[:, H:]], -1)
    m = GaussianLSTMPredictor(F, epochs=4, hidden=64, dropout=0.1).fit(hist[:1600], fut[:1600])
    mean, sig = m.predict_dist(hist[1600:])
    mmc, smc = m.predict_mc(hist[1600:], T=5)
    assert mean.shape == (400, F, 2) and sig.shape == (400, F, 2) and np.all(sig > 0)
    assert mmc.shape == (400, F, 2) and np.all(smc > 0) and np.all(np.isfinite(mmc))
    print(f"ok gaussian lstm + mc dropout on {m.device}: median sigma along/cross at 10 min "
          f"{np.median(sig[:, -1, 0]):.0f}/{np.median(sig[:, -1, 1]):.0f} m (MC {np.median(smc[:, -1, 0]):.0f}/{np.median(smc[:, -1, 1]):.0f} m)")


def test_lstm(seed=2):
    rng = np.random.default_rng(seed)
    n, H, F, dt = 3000, CFG.history_steps, CFG.horizon_steps, CFG.resample_s
    sog = rng.uniform(3, 8, n)
    cog = rng.uniform(0, 2 * np.pi, n)
    turn = rng.normal(0, 0.002, n)
    t = np.arange(-H + 1, F + 1) * dt
    c = cog[:, None] + turn[:, None] * t[None]
    x = np.cumsum(sog[:, None] * np.sin(c) * dt, 1)
    y = np.cumsum(sog[:, None] * np.cos(c) * dt, 1)
    hist = np.stack([x[:, :H], y[:, :H], np.repeat(sog[:, None], H, 1), np.mod(c[:, :H], 2 * np.pi)], -1)
    fut = np.stack([x[:, H:], y[:, H:]], -1)
    m = LSTMPredictor(F, epochs=8, hidden=64).fit(hist[:2500], fut[:2500], val=(hist[2500:], fut[2500:]))
    p = m.predict(hist[2500:])
    cv = ConstantVelocity(dt).predict(hist[2500:], F)
    ade = np.hypot(*(p - fut[2500:]).transpose(2, 0, 1)).mean()
    ade_cv = np.hypot(*(cv - fut[2500:]).transpose(2, 0, 1)).mean()
    assert p.shape == (500, F, 2) and np.isfinite(ade)
    print(f"ok lstm on {m.device}: val ADE {m.history[0]['val_ade_m']:.0f} m -> {ade:.0f} m after "
          f"{len(m.history)} epochs (constant-velocity {ade_cv:.0f} m)")


def test_window_samples(seed=5):
    from ais_cp.episodes import Episodes, window_samples
    rng = np.random.default_rng(seed)
    H, R, F, n = CFG.history_steps, 40, CFG.horizon_steps, 500
    tgt = rng.normal(size=(n, H + R, 4)); L = rng.integers(F, R + 1, n)
    for i in range(n):
        tgt[i, H + L[i]:] = np.nan
    ep = Episodes(np.array(["HO"] * n), np.arange(n), np.zeros(n), np.array(["t"] * n), np.array(["o"] * n),
                  tgt, tgt.copy(), np.zeros(n), np.full(n, 600.0), np.array([""] * n))
    s, k = window_samples(ep, F, mode="random", seed=0)
    assert np.all(k >= 0) and np.all(k <= L - F) and np.isfinite(s.hist).all() and np.isfinite(s.fut).all()
    assert np.allclose(s.fut[:, 0], tgt[np.arange(n), H + k, :2]) and np.allclose(s.hist[:, -1], tgt[np.arange(n), H - 1 + k])
    assert len(np.unique(k)) > 10 and np.all(s.t0 == k * CFG.resample_s)
    s0, k0 = window_samples(ep, F, mode="onset")
    assert np.all(k0 == 0) and np.allclose(s0.hist, tgt[:, :H]) and np.allclose(s0.fut, tgt[:, H:H + F, :2])
    print(f"ok window samples: k in [0, L-F], mean k {k.mean():.1f}; onset mode = original samples")


def test_ship_domain_planner():
    import math
    from ais_cp.config import NM
    from ais_cp.episodes import Episodes
    from ais_cp.planner import PlannerConfig, SamplingMPC, domain_radius
    from ais_cp.replay import precompute, run_episode
    R = (0.85 * NM, 0.45 * NM, 0.70 * NM)
    b = np.radians([0, 60, 112, 113, 180, 247, 248, 300, -30])
    assert np.allclose(domain_radius(b, R), [R[0], R[0], R[0], R[1], R[1], R[1], R[2], R[2], R[2]])
    H, Rr, dtt, V = CFG.history_steps, 40, CFG.resample_s, 6.0
    k = np.arange(-(H - 1), Rr + 1)[None]
    t_cpa = 600.0
    own = np.stack([0 * k, V * dtt * k, V + 0 * k, 0 * k], -1).astype(float)
    tgt = np.stack([-V * (dtt * k - t_cpa), V * t_cpa + 0 * k, V + 0 * k, np.full(k.shape, 1.5 * np.pi)], -1).astype(float)
    ep = Episodes(np.array(["CR_standon"]), np.array([1]), np.array([0]), np.array(["t"]), np.array(["o"]),
                  tgt, own, np.array([0.0]), np.array([t_cpa]), np.array([""]))
    preds, Ls = precompute(ep, [0], _CVStub())
    pt = lambda sig, g: (np.zeros(len(sig)), np.zeros(len(sig)))
    m = run_episode(ep, 0, preds[0], Ls[0], pt, SamplingMPC(PlannerConfig(), domain=R), keep_traj=True)
    m0 = run_episode(ep, 0, preds[0], Ls[0], pt, SamplingMPC(PlannerConfig()), keep_traj=True)
    assert m["rule_violation_steps"] == 0 and not m["bow_crossing"]
    assert m["min_dist_m"] > m0["min_dist_m"] and m["min_dist_m"] >= 0.45 * NM, (m["min_dist_m"], m0["min_dist_m"])
    print(f"ok ship-domain planner: sector radii by bearing; crossing min dist {m['min_dist_m']:.0f} m "
          f"(point + d_safe {m0['min_dist_m']:.0f} m), lost progress {m['lost_progress_m']:.0f} m")


def test_analogue_band(seed=6):
    from ais_cp.analogue import AnalogueBand
    rng = np.random.default_rng(seed)
    n, H, F, dt = 3000, CFG.history_steps, CFG.horizon_steps, CFG.resample_s
    sog = rng.uniform(4, 6, n); cog = rng.uniform(0, 2 * np.pi, n)
    x0, y0 = rng.uniform(-5e3, 5e3, n), rng.uniform(-5e3, 5e3, n)
    t = np.arange(-H + 1, F + 1) * dt
    x = x0[:, None] + sog[:, None] * np.sin(cog)[:, None] * t; y = y0[:, None] + sog[:, None] * np.cos(cog)[:, None] * t
    hist = np.stack([x[:, :H], y[:, :H], np.repeat(sog[:, None], H, 1), np.repeat(cog[:, None], H, 1)], -1)
    fut = np.stack([x[:, H:], y[:, H:]], -1)
    A = AnalogueBand(k=20).fit(hist[:2500], fut[:2500])
    mu, sig = A.predict_dist(hist[2500:])
    err = np.hypot(*(mu - fut[2500:]).transpose(2, 0, 1))[:, -1]
    assert mu.shape == (500, F, 2) and sig.shape == (500, F, 2) and np.all(sig >= 1.0)
    assert np.median(err) < 0.1 * np.median(sog[2500:]) * F * dt, np.median(err)
    print(f"ok analogue band: median 10-min error {np.median(err):.0f} m on straight tracks (speed spread only)")


def test_gaussian_transformer(seed=8):
    from ais_cp.predictor import GaussianTransformerPredictor
    rng = np.random.default_rng(seed)
    n, H, F, dt = 1500, CFG.history_steps, CFG.horizon_steps, CFG.resample_s
    sog = rng.uniform(3, 8, n); cog = rng.uniform(0, 2 * np.pi, n)
    t = np.arange(-H + 1, F + 1) * dt
    x = np.cumsum(sog[:, None] * np.sin(cog)[:, None] * dt + 0 * t, 1); y = np.cumsum(sog[:, None] * np.cos(cog)[:, None] * dt + 0 * t, 1)
    hist = np.stack([x[:, :H], y[:, :H], np.repeat(sog[:, None], H, 1), np.repeat(cog[:, None], H, 1)], -1)
    fut = np.stack([x[:, H:], y[:, H:]], -1)
    m = GaussianTransformerPredictor(F, epochs=3).fit(hist[:1200], fut[:1200], val=(hist[1200:], fut[1200:]))
    mean, sig = m.predict_dist(hist[1200:])
    assert mean.shape == (300, F, 2) and np.all(sig > 0) and np.all(np.isfinite(mean))
    print(f"ok gaussian transformer on {m.device}: val ADE {m.history[0]['val_ade_m']:.0f} -> {m.history[-1]['val_ade_m']:.0f} m in 3 epochs")


def test_unionbound_fallback(seed=9):
    import run_planner
    rng = np.random.default_rng(seed)
    F = CFG.horizon_steps
    def pack(n_big, n_small):
        g = np.array(["CR_standon"] * n_big + ["HO"] * n_small)
        n = len(g); mu = rng.normal(0, 1, (n, F, 2)); fut = mu + rng.normal(0, 50, (n, F, 2))
        return mu, np.full((n, F, 2), 50.0), fut, rng.uniform(0, 6, n), g
    obj, regions = run_planner._calibrate(pack(400, 100), pack(400, 100), 0.05)
    assert obj["ub_inf_groups"] == ["HO"]
    A_, B_ = regions["cp_mondrian_unionbound"](np.ones((F, 2)), "HO")
    assert np.all(np.isfinite(A_)) and np.allclose(A_, obj["ub"].q["__all__"]) and np.allclose(A_, B_)
    print("ok union-bound fallback flagged for HO")


def test_analysis_statistics(seed=10):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import main_analysis as M
    adj = M.holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02]), adj
    rng = np.random.default_rng(seed)
    days = np.repeat(np.arange(14), 200)
    iid = rng.random(len(days)) < 0.95
    ci = M.block_bootstrap(days, lambda idx: iid[idx].mean())
    assert ci[0] < 0.95 < ci[1] + 0.01, ci
    day_p = np.clip(0.95 + rng.normal(0, 0.03, 14), 0, 1)
    dep = rng.random(len(days)) < day_p[days]
    w_iid = np.diff(ci)[0]
    w_dep = np.diff(M.block_bootstrap(days, lambda idx: dep[idx].mean()))[0]
    assert w_dep > 1.5 * w_iid, (w_iid, w_dep)
    r = M.mcnemar([1, 0, 0, 1, 0], [1, 1, 1, 0, 0])
    assert r["ours_only"] == 1 and r["other_only"] == 2 and r["favours_ours"]
    b = rng.lognormal(0, 0.3, len(days))
    a_ = 0.25 * b
    a_[:50] *= 200
    mr, rr = M.median_ratio_with_ci(a_, b, days, days), M.ratio_with_ci(a_, b, days, days)
    assert abs(mr["ratio"] - 0.25) < 0.02 and rr["ratio"] > 1 and mr["frac_windows_a_smaller"] > 0.97, (mr, rr)
    print(f"ok analysis statistics: Holm; day-block CI width {w_iid:.3f} (iid) vs {w_dep:.3f} (day effects); McNemar; "
          f"median-area ratio {mr['ratio']:.2f} vs mean-area ratio {rr['ratio']:.2f} with 2% heavy windows")


def test_split_horizon_and_oracle(reps=30, n=1500, a=0.05, a_far=0.2):
    from ais_cp.conformal import AdaptiveTubeCP, SplitHorizon
    import run_planner
    F, nn = CFG.horizon_steps, 10
    G = ["HO", "CR_standon", "CR_giveway"]
    near, far = [], []
    for s in range(reps):
        rng = np.random.default_rng(100 + s)
        cal, te = _hetero(n, F, rng, G), _hetero(n, F, rng, G)
        fit = lambda p, al, sl: AdaptiveTubeCP(al).fit(p[0][:, sl], p[1][:, sl], p[2], p[4][:, sl], p[3])
        M = SplitHorizon(fit(cal, a, slice(0, nn)), fit(cal, a_far, slice(nn, None)), nn)
        ins = M.evaluate(te[0], te[1], te[2], te[4], te[3])["inside"]
        near.append(ins[:, :nn].all(1).mean()); far.append(ins[:, nn:].all(1).mean())
        A, B = M.axes(te[4], te[3])
        assert A.shape == (n, F) and B.shape == (n, F)
    se = lambda p: np.sqrt(p * (1 - p) / (n * reps))
    assert np.mean(near) >= 1 - a - 3 * se(1 - a) and np.mean(far) >= 1 - a_far - 3 * se(1 - a_far), (np.mean(near), np.mean(far))
    rng = np.random.default_rng(1)
    def pack(m):
        g = np.array(["CR_standon"] * m + ["HO"] * m)
        mu = rng.normal(0, 1, (2 * m, F, 2)); fut = mu + rng.normal(0, 50, (2 * m, F, 2))
        return mu, np.full((2 * m, F, 2), 50.0), fut, rng.uniform(0, 6, 2 * m), g
    obj, regions = run_planner._calibrate(pack(400), pack(400), 0.05, split=(nn, 0.2))
    for rk in ("cp_mondrian", "cp_global", "cp_mondrian_fixed", "cp_mondrian_iso", "cp_mondrian_unionbound", "gauss"):
        A_, B_ = regions[rk](np.full((F, 2), 50.0), "HO")
        assert A_.shape == (F,) and np.all(np.isfinite(A_)), rk
    Qn, Qf = obj["ad_m"].near.Q["HO"], obj["ad_m"].far.Q["HO"]
    assert Qf < Qn * 1.5, (Qn, Qf)
    from ais_cp.episodes import Episodes
    from ais_cp.replay import oracle_predictions
    Hh, R = CFG.history_steps, 40
    k = np.arange(-(Hh - 1), R + 1)[None]
    tgt = np.stack([10.0 * k, 0 * k, 0.33 + 0 * k, np.full(k.shape, np.pi / 2)], -1).astype(float)
    tgt[:, Hh + 30:] = np.nan
    ep = Episodes(np.array(["HO"]), np.array([1]), np.array([0]), np.array(["t"]), np.array(["o"]), tgt, tgt.copy(),
                  np.array([0.0]), np.array([600.0]), np.array([""]))
    o = oracle_predictions(ep, [0], {0: 30}, F)[0]
    assert np.allclose(o["mu"][0], tgt[0, Hh:Hh + F, :2]) and np.isfinite(o["mu"]).all()
    assert np.allclose(o["mu"][25, -1, 0], tgt[0, Hh - 1 + 25 + 5, 0] + 0.33 * 30 * (F - 5), atol=1e-6)
    print(f"ok split horizon: near joint {np.mean(near):.4f} (>= {1 - a}), far joint {np.mean(far):.4f} (>= {1 - a_far}); "
          "all split regions finite; oracle predictions = recorded future + constant-velocity tail")


if __name__ == "__main__":
    test_split_quantile()
    with tempfile.TemporaryDirectory() as tmp:
        test_preprocess_and_encounters(tmp)
    test_classify_pair_symmetry()
    test_conformal()
    test_tube_validity_over_seeds()
    test_adaptive_tube_validity_over_seeds()
    test_adaptive_tube_fallback_and_shapes()
    test_gaussian_ellipse()
    test_ellipse_distance()
    test_ownship_and_rules()
    test_closed_loop_crossing()
    test_window_samples()
    test_ship_domain_planner()
    test_analogue_band()
    test_unionbound_fallback()
    test_analysis_statistics()
    test_split_horizon_and_oracle()
    test_lstm()
    test_gaussian_lstm()
    test_gaussian_transformer()
    print("ALL TESTS PASSED")

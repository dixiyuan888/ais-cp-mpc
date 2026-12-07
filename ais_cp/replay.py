"""Closed-loop replay of recorded encounters with a simulated own ship and a non-reactive replayed target;
per-encounter metrics and in-loop coverage.
"""
import math
import time

import numpy as np

from .config import CFG
from .geometry import along_cross
from .planner import OwnState, Reference, SamplingMPC, is_active, rule_mode, simulate

H = CFG.history_steps


def target_steps(ep, i):
    ok = np.isfinite(ep.tgt[i, H:, 0])
    return int(np.argmin(ok)) if not ok.all() else len(ok)


def precompute(ep, idx, predictor, horizon=None):
    Ls = {i: target_steps(ep, i) for i in idx}
    W = np.concatenate([np.stack([ep.tgt[i, k:k + H] for k in range(Ls[i])]) for i in idx])
    mu, sig = predictor.predict_dist(W)
    if horizon is not None:
        mu, sig = mu[:, :horizon], sig[:, :horizon]
    out, o = {}, 0
    for i in idx:
        L = Ls[i]
        out[i] = {"mu": mu[o:o + L], "sig": sig[o:o + L], "heading": W[o:o + L, -1, 3]}
        o += L
    return out, Ls


def make_regions(alpha, adaptive_mondrian, adaptive_global, fixed_mondrian):
    k = math.sqrt(-2.0 * math.log(alpha))
    zero = lambda sig: np.zeros(len(sig))
    return {
        "point": lambda sig, g: (zero(sig), zero(sig)),
        "gauss": lambda sig, g: (k * sig[:, 0], k * sig[:, 1]),
        "cp_global": lambda sig, g: tuple(x[0] for x in adaptive_global.axes(sig[None], np.array([g]))),
        "cp_mondrian_fixed": lambda sig, g: tuple(x[0] for x in fixed_mondrian.axes(np.array([g]))),
        "cp_mondrian": lambda sig, g: tuple(x[0] for x in adaptive_mondrian.axes(sig[None], np.array([g]))),
    }


def in_loop_coverage(ep, i, pred, L, region):
    g = ep.group[i]
    F = pred["mu"].shape[1]
    hits = []
    for k in range(0, L - F + 1):
        truth = ep.tgt[i, H + k:H + k + F, :2]
        ex, ey = truth[:, 0] - pred["mu"][k, :, 0], truth[:, 1] - pred["mu"][k, :, 1]
        ea, ec = along_cross(ex[None], ey[None], np.array([pred["heading"][k]]))
        A, B = region(pred["sig"][k], g)
        A, B = np.maximum(A, 1.0), np.maximum(B, 1.0)
        hits.append(bool(np.all((ea[0] / A) ** 2 + (ec[0] / B) ** 2 <= 1.0)))
    return hits


def in_loop_coverage_split(ep, i, pred, L, region, n_near=None):
    g = ep.group[i]
    F = pred["mu"].shape[1]
    n = F if not n_near or n_near >= F else n_near
    out = []
    for k in range(0, L - F + 1):
        truth = ep.tgt[i, H + k:H + k + F, :2]
        ex, ey = truth[:, 0] - pred["mu"][k, :, 0], truth[:, 1] - pred["mu"][k, :, 1]
        ea, ec = along_cross(ex[None], ey[None], np.array([pred["heading"][k]]))
        A, B = region(pred["sig"][k], g)
        A, B = np.maximum(A, 1.0), np.maximum(B, 1.0)
        ins = (ea[0] / A) ** 2 + (ec[0] / B) ** 2 <= 1.0
        out.append((bool(ins.all()), bool(ins[:n].all()), bool(ins[n:].all()) if n < F else True))
    return out


def oracle_predictions(ep, idx, Ls, F, dt=CFG.resample_s):
    out = {}
    for i in idx:
        T = ep.tgt[i]
        mus = []
        for k in range(Ls[i]):
            fut = np.full((F, 2), np.nan)
            seg = T[H + k:H + k + F, :2]
            fut[:len(seg)] = seg
            ok = np.isfinite(fut[:, 0])
            n_ok = F if ok.all() else int(np.argmin(ok))
            if n_ok < F:
                last = T[H - 1 + k + n_ok]
                tau = np.arange(1, F - n_ok + 1) * dt
                fut[n_ok:] = last[:2] + np.stack([last[2] * np.sin(last[3]) * tau, last[2] * np.cos(last[3]) * tau], -1)
            mus.append(fut)
        out[i] = {"mu": np.stack(mus), "sig": np.ones((Ls[i], F, 2)), "heading": T[H - 1:H - 1 + Ls[i], 3]}
    return out


def run_episode(ep, i, pred, L, region, planner: SamplingMPC, keep_traj=False, plant=None):
    cfg = planner.cfg
    o = ep.own[i, H - 1]
    V = max(float(o[2]), 0.5)
    st = OwnState(float(o[0]), float(o[1]), float(o[3]), 0.0, V)
    ref = Reference(st.x, st.y, st.psi, V)
    if plant is not None:
        st0 = st
        plant.reset(st, V)
    g, mode = ep.group[i], rule_mode(ep.group[i], ep.pass_side[i])
    committed, slowed, prev = None, False, ref.psi
    pos = [np.array([[st.x, st.y]])]
    speed = [V]
    log = []
    t_plan = 0.0
    for k in range(L):
        tg = ep.tgt[i, H - 1 + k]
        active = is_active(st, tg[:2], tg[2], tg[3], cfg)
        if not active:
            committed, slowed = None, False
        A, B = region(pred["sig"][k], g)
        t1 = time.perf_counter()
        (psi_cmd, V_cmd), info = planner.plan(st, ref, [(pred["mu"][k], A, B, pred["heading"][k])], mode, active,
                                              committed, prev, slowed=slowed)
        t_plan += time.perf_counter() - t1
        if active and abs(info["offset_deg"]) >= cfg.min_alteration_deg and committed is None:
            committed = "stbd" if info["offset_deg"] > 0 else "port"
        if active and info["speed_factor"] < 1.0:
            slowed = True
        info.update(k=k, active=active)
        log.append(info)
        if plant is None:
            p, (x, y, psi, r, Vn) = simulate(st, [psi_cmd], cfg.replan_s, cfg, sample_every=cfg.dt, V_cmd=[V_cmd])
            pos.append(p[0])
            st = OwnState(float(x[0]), float(y[0]), float(psi[0]), float(r[0]), float(Vn[0]))
        else:
            p0, st = plant.step(st, psi_cmd, V_cmd, cfg.replan_s, cfg.dt)
            pos.append(p0)
        speed.append(st.V)
        prev = psi_cmd
    own = np.concatenate(pos)
    t = np.arange(len(own)) * cfg.dt
    tt = np.arange(L + 1) * cfg.replan_s
    trec = ep.tgt[i, H - 1:H + L]
    tgt = np.stack([np.interp(t, tt, trec[:, 0]), np.interp(t, tt, trec[:, 1])], -1)
    dist = np.hypot(*(own - tgt).T)
    j = int(np.argmin(dist))
    hc = trec[np.minimum(np.round(t / cfg.replan_s).astype(int), L), 3]
    rel = own - tgt
    al = rel[:, 0] * np.sin(hc) + rel[:, 1] * np.cos(hc)
    cr = rel[:, 0] * np.cos(hc) - rel[:, 1] * np.sin(hc)
    ahead = float(al[j])
    sc = np.flatnonzero(np.sign(cr[1:]) != np.sign(cr[:-1]))
    bow = [float(al[s]) for s in sc if al[s] > 0 and dist[s] < CFG.enc_range_nm * 1852]
    straight = np.stack([ref.x0 + V * t * np.sin(ref.psi), ref.y0 + V * t * np.cos(ref.psi)], -1)
    dref = np.hypot(*(straight - tgt).T)
    act = [s for s in log if s["active"]]
    m = {"episode": int(i), "enc_id": int(ep.enc_id[i]), "group": str(g), "mode": mode, "steps": L,
         "tcpa0_s": float(ep.tcpa0[i]), "range0_m": float(np.hypot(*(ep.tgt[i, H - 1, :2] - ep.own[i, H - 1, :2]))),
         "min_dist_m": float(dist.min()), "t_min_s": float(t[j]), "ref_min_dist_m": float(dref.min()),
         "viol_dsafe": bool(dist.min() < cfg.d_safe), "ref_viol_dsafe": bool(dref.min() < cfg.d_safe),
         "own_ahead_at_cpa_m": ahead,
         "bow_crossing": bool(bow), "bow_crossing_dist_m": (min(bow) if bow else None),
         "lost_progress_m": float(V * t[-1] - ref.along(own[-1])), "final_cross_track_m": float(ref.cross_track(own[-1])),
         "max_abs_offset_deg": float(max(abs(s["offset_deg"]) for s in log)),
         "acted": bool(any(abs(s["offset_deg"]) > 0 or s["speed_factor"] < 1 for s in act)),
         "slowed": bool(any(s["speed_factor"] < 1 for s in act)),
         "slow_steps": int(sum(s["speed_factor"] < 1 for s in log)),
         "min_speed_ratio": float(min(speed) / V),
         "emergency_steps": int(sum(s["emergency"] for s in log)),
         "rule_departure_steps": int(sum(s["departure"] for s in act)),
         "rule_violation_steps": int(sum((not s["rule_ok"]) and not s["departure"] for s in act)),
         "plan_ms_mean": 1000 * t_plan / L}
    if plant is not None:
        hold = np.concatenate([[[st0.x, st0.y]], plant.hold_course(st0, ref.psi, V, L * cfg.replan_s, cfg.dt)])
        dh = np.hypot(*(hold - tgt).T)
        m.update(plant_noact_min_dist_m=float(dh.min()), plant_noact_viol_dsafe=bool(dh.min() < cfg.d_safe),
                 ref_speed_ms=float(V), **plant.metrics())
    if keep_traj:
        m["traj"] = {"own": own[::int(cfg.replan_s / cfg.dt)].tolist(), "tgt": trec[:, :2].tolist(),
                     "ref_end": straight[-1].tolist(), "log": log}
    return m

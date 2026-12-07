"""Own ship (first-order Nomoto model with PD autopilot), point-to-ellipse distance, COLREGs admissible course
offsets and the sampling MPC.
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .config import CFG, NM
from .geometry import cpa


@dataclass(frozen=True)
class PlannerConfig:
    d_safe: float = CFG.d_safe_nm * NM
    replan_s: float = 30.0
    horizon_steps: int = CFG.horizon_steps
    dt: float = 2.0
    offsets_deg: tuple = tuple(range(-60, 61, 5))
    speed_factors: tuple = (1.0,)
    min_alteration_deg: float = 15.0
    nomoto_K: float = 0.03
    nomoto_T: float = 40.0
    speed_T: float = 180.0
    rudder_max_deg: float = 20.0
    wn: float = 0.05
    zeta: float = 1.0
    w_ct: float = 1.0
    w_ref: float = 5.0
    w_chg: float = 5.0
    w_prog: float = 1.0
    check_substeps: int = 1
    active_range_m: float = CFG.enc_range_nm * NM


@dataclass
class OwnState:
    x: float
    y: float
    psi: float
    r: float
    V: float


def wrap_pi(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def simulate(st: OwnState, psi_cmd, duration, cfg: PlannerConfig, sample_every=None, V_cmd=None):
    psi_cmd = np.atleast_1d(np.asarray(psi_cmd, dtype=float))
    C = len(psi_cmd)
    V_cmd = np.full(C, st.V, float) if V_cmd is None else np.broadcast_to(np.asarray(V_cmd, float), (C,))
    K, T = cfg.nomoto_K, cfg.nomoto_T
    Kp, Kd = cfg.wn ** 2 * T / K, (2 * cfg.zeta * cfg.wn * T - 1) / K
    dmax = math.radians(cfg.rudder_max_deg)
    x, y = np.full(C, st.x, float), np.full(C, st.y, float)
    psi, r, V = np.full(C, st.psi, float), np.full(C, st.r, float), np.full(C, st.V, float)
    n = int(round(duration / cfg.dt))
    every = int(round((sample_every or cfg.replan_s) / cfg.dt))
    out = []
    for i in range(1, n + 1):
        delta = np.clip(Kp * wrap_pi(psi_cmd - psi) - Kd * r, -dmax, dmax)
        r = r + cfg.dt * (K * delta - r) / T
        psi = psi + cfg.dt * r
        V = V + cfg.dt * (V_cmd - V) / cfg.speed_T
        x = x + cfg.dt * V * np.sin(psi)
        y = y + cfg.dt * V * np.cos(psi)
        if i % every == 0:
            out.append(np.stack([x, y], -1))
    return np.stack(out, 1), (x, y, np.mod(psi, 2 * np.pi), r, V)


def ellipse_distance(u, v, a, b, iters=60):
    u, v = np.abs(np.asarray(u, float)), np.abs(np.asarray(v, float))
    a, b = np.maximum(np.asarray(a, float), 1.0), np.maximum(np.asarray(b, float), 1.0)
    u, v, a, b = np.broadcast_arrays(u, v, a, b)
    lev = (u / a) ** 2 + (v / b) ** 2
    lo = np.zeros_like(u)
    hi = np.maximum(a, b) * np.hypot(u, v)
    a2, b2 = a * a, b * b
    for _ in range(iters):
        t = 0.5 * (lo + hi)
        f = (a * u / (t + a2)) ** 2 + (b * v / (t + b2)) ** 2 - 1.0
        pos = f > 0
        lo = np.where(pos, t, lo)
        hi = np.where(pos, hi, t)
    t = 0.5 * (lo + hi)
    d = np.hypot(u - a2 * u / (t + a2), v - b2 * v / (t + b2))
    return np.where(lev > 1.0, d, -(1.0 - np.sqrt(lev)) * np.minimum(a, b))


def rule_mode(group, pass_side=""):
    return {"CR_standon": "giveway_crossing", "HO": "head_on", "OT_overtaken": "overtaking",
            "PASS": "pass_port" if pass_side == "port" else "pass_stbd",
            "CR_giveway": "standon", "OT_overtaking": "standon"}[group]


def allowed(off_deg, mode, active, committed, cfg: PlannerConfig, spd=None, slowed=False):
    off = np.asarray(off_deg, float)
    spd = np.ones(len(off)) if spd is None else np.asarray(spd, float)
    if not active:
        return np.ones(len(off), bool)
    m = cfg.min_alteration_deg
    stbd, port, zero = off >= m, off <= -m, off == 0
    slow = spd < 1.0
    if mode in ("giveway_crossing", "head_on", "pass_port"):
        course = stbd if committed else (stbd | zero)
    elif mode == "pass_stbd":
        course = port if committed else (port | zero)
    elif mode == "overtaking":
        course = {"stbd": stbd, "port": port}.get(committed, stbd | port | zero)
    else:
        raise ValueError(f"mode {mode} not handled by the prototype (own ship must be give-way/passing)")
    speed = slow if slowed else np.ones(len(off), bool)
    if mode == "head_on":
        speed = speed & ~(slow & zero)
    return course & speed


def is_active(st: OwnState, tgt_xy, tgt_sog, tgt_cog, cfg: PlannerConfig):
    px, py = tgt_xy[0] - st.x, tgt_xy[1] - st.y
    vx = tgt_sog * np.sin(tgt_cog) - st.V * np.sin(st.psi)
    vy = tgt_sog * np.cos(tgt_cog) - st.V * np.cos(st.psi)
    tcpa, _ = cpa(np.array(px), np.array(py), np.array(vx), np.array(vy))
    return bool(np.hypot(px, py) < cfg.active_range_m and float(tcpa) > 0)


@dataclass
class Reference:
    x0: float
    y0: float
    psi: float
    V: float = 0.0

    def cross_track(self, pos):
        dx, dy = pos[..., 0] - self.x0, pos[..., 1] - self.y0
        return dx * np.cos(self.psi) - dy * np.sin(self.psi)

    def along(self, pos):
        dx, dy = pos[..., 0] - self.x0, pos[..., 1] - self.y0
        return dx * np.sin(self.psi) + dy * np.cos(self.psi)


def domain_radius(bearing, radii):
    b = np.mod(bearing, 2 * np.pi)
    return np.where(b < np.radians(112.5), radii[0], np.where(b > np.radians(247.5), radii[2], radii[1]))


@dataclass
class SamplingMPC:
    cfg: PlannerConfig = field(default_factory=PlannerConfig)
    colregs: bool = True
    domain: tuple = None

    def __post_init__(self):
        off = np.array(self.cfg.offsets_deg, float)
        spd = np.array(self.cfg.speed_factors, float)
        self.off_deg = np.tile(off, len(spd))
        self.spd = np.repeat(spd, len(off))

    @staticmethod
    def densify(mu, A, B, sub):
        F = len(mu)
        knots = np.arange(0, F + 1)
        mu0 = 2 * mu[0] - mu[1] if F > 1 else mu[0]
        M = np.vstack([mu0[None], mu])
        t = np.arange(1, F * sub + 1) / sub
        Ad, Bd = np.concatenate([[A[0]], A]), np.concatenate([[B[0]], B])
        return (np.stack([np.interp(t, knots, M[:, 0]), np.interp(t, knots, M[:, 1])], -1),
                np.interp(t, knots, Ad), np.interp(t, knots, Bd))

    def clearance(self, pos, targets):
        clr = np.full(pos.shape[:2], np.inf)
        sub = self.cfg.check_substeps
        for mu, A, B, h in targets:
            if sub > 1:
                mu, A, B = self.densify(mu, A, B, sub)
            assert mu.shape[0] == pos.shape[1], "prediction horizon must equal the planner horizon"
            d = pos - mu[None]
            u = d[..., 0] * np.sin(h) + d[..., 1] * np.cos(h)
            v = d[..., 0] * np.cos(h) - d[..., 1] * np.sin(h)
            clr = np.minimum(clr, ellipse_distance(u, v, A[None], B[None]))
        return clr

    def plan(self, st: OwnState, ref: Reference, targets, mode, active, committed, prev_cmd, slowed=False):
        cfg = self.cfg
        T_h = cfg.horizon_steps * cfg.replan_s
        psi_c = np.mod(ref.psi + np.radians(self.off_deg), 2 * np.pi)
        V_c = ref.V * self.spd
        sub = cfg.check_substeps
        pos, _ = simulate(st, psi_c, T_h, cfg, V_cmd=V_c, sample_every=cfg.replan_s / sub)
        if self.domain is None:
            margin = self.clearance(pos, targets).min(1) - cfg.d_safe
        else:
            prev = np.concatenate([np.broadcast_to([st.x, st.y], (len(pos), 1, 2)), pos[:, :-1]], 1)
            hd = np.arctan2(pos[..., 0] - prev[..., 0], pos[..., 1] - prev[..., 1])
            margin = np.full(len(pos), np.inf)
            for mu, A, B, _ in targets:
                if sub > 1:
                    mu = self.densify(mu, A, B, sub)[0]
                rel = mu[None] - pos
                dist = np.hypot(rel[..., 0], rel[..., 1])
                R = domain_radius(np.arctan2(rel[..., 0], rel[..., 1]) - hd, self.domain)
                margin = np.minimum(margin, (dist - R).min(1))
        safe = margin >= 0
        rule_ok = allowed(self.off_deg, mode, active, committed, cfg, spd=self.spd, slowed=slowed)
        ok = safe & (rule_ok if self.colregs else True)
        departure = False
        if ok.any():
            pos_s = pos[:, sub - 1::sub]
            prog = ref.along(pos_s[:, -1]) - ref.along(np.array([st.x, st.y]))
            J = (cfg.w_ct * np.abs(ref.cross_track(pos_s)).mean(1) + cfg.w_ref * np.abs(self.off_deg)
                 + cfg.w_chg * np.degrees(np.abs(wrap_pi(psi_c - prev_cmd)))
                 + cfg.w_prog * np.maximum(ref.V * T_h - prog, 0.0))
            J = np.where(ok, J, np.inf)
            j, emergency = int(np.argmin(J)), False
        else:
            emergency = True
            pool = rule_ok if self.colregs else np.ones_like(rule_ok)
            j = int(np.argmax(np.where(pool, margin, -np.inf)))
            if self.colregs and not pool.all():
                pts = [(mu, np.zeros_like(A), np.zeros_like(B), h) for mu, A, B, h in targets]
                m_pt = self.clearance(pos, pts).min(1) - cfg.d_safe
                if np.where(pool, m_pt, -np.inf).max() < 0:
                    j, departure = int(np.argmax(m_pt)), True
        return (psi_c[j], V_c[j]), {"offset_deg": float(self.off_deg[j]), "speed_factor": float(self.spd[j]),
                                    "margin": float(margin[j]), "emergency": emergency, "departure": departure,
                                    "rule_ok": bool(rule_ok[j]), "n_safe": int(safe.sum()), "n_ok": int(ok.sum())}

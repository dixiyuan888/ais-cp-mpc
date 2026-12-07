"""Executing own-ship models for the closed-loop replay: the planner's Nomoto model behind a plant interface (E0),
and a 3-DOF MMG model of the KVLCC2 (Yasukawa and Yoshimura, 2015) with a PD autopilot, wind loads
(Blendermann, 1994) and a uniform current (E1-E3).
"""
import math
import zlib

import numpy as np

from .planner import OwnState, simulate

KN = 1852.0 / 3600.0
RHO, RHO_AIR = 1025.0, 1.23

L, B, D_DRAFT, VOL, XG = 320.0, 58.0, 20.8, 312600.0, 11.2
DP, HR, AR = 9.86, 15.80, 112.5
XVV, XVR, XRR, XVVVV = -0.040, 0.002, 0.011, 0.771
YV, YR, YVVV, YVVR, YVRR, YRRR = -0.315, 0.083, -1.607, 0.379, -0.391, 0.008
NV, NR, NVVV, NVVR, NVRR, NRRR = -0.137, -0.049, -0.030, -0.294, 0.055, -0.013
MX_, MY_, JZ_ = 0.022, 0.223, 0.011
TP, TR, AH, XH_ = 0.220, 0.387, 0.312, -0.464
C1, C2_POS, C2_NEG = 2.0, 1.6, 1.1
GR_NEG, GR_POS, LR_ = 0.395, 0.640, -0.710
EPS, KAPPA, FALPHA = 1.09, 0.50, 2.747
K0, K1, K2 = 0.2931, -0.2753, -0.1385
WP0 = 0.35
KZZ = 0.25
RUDDER_MAX = math.radians(35.0)
RUDDER_RATE = math.radians(1.76)
XR_ = -0.5
ETA = DP / HR
XP_ = -0.48
R0_ = 0.008
NOMOTO_KP_, NOMOTO_TP_ = 2.093837183992268, 5.751298586848374
WN_PRIME = 2.0

_M = RHO * VOL
_ND_M = 0.5 * RHO * L ** 2 * D_DRAFT
_MX, _MY = MX_ * _ND_M, MY_ * _ND_M
_JZ = JZ_ * 0.5 * RHO * L ** 4 * D_DRAFT
_IZG = _M * (KZZ * L) ** 2
_A11 = _M + _MX
_A22, _A23 = _M + _MY, XG * _M
_A33 = _IZG + XG ** 2 * _M + _JZ
_DET = _A22 * _A33 - _A23 * _A23
_XR, _XH = XR_ * L, XH_ * L

CDT, CDL_AF_HEAD, CDL_AF_STERN, DELTA_W = 0.70, 0.90, 0.55, 0.40
DEPTH = 30.0
FREEBOARD = DEPTH - D_DRAFT
HOUSE_L, HOUSE_B, HOUSE_H, HOUSE_X = 45.0, 40.0, 25.0, -132.5
AL = L * FREEBOARD + HOUSE_L * HOUSE_H
AF = B * FREEBOARD + HOUSE_B * HOUSE_H
SL = HOUSE_L * HOUSE_H * HOUSE_X / AL
LOA = 325.0


def wind_force(ua, va):
    Ua2 = ua * ua + va * va
    if Ua2 < 1e-12:
        return 0.0, 0.0, 0.0
    gam = math.atan2(-va, -ua)
    e = abs(gam)
    cdl_af = CDL_AF_HEAD if e < 0.5 * math.pi else CDL_AF_STERN
    cdl = cdl_af * AF / AL
    den = 1.0 - 0.5 * DELTA_W * (1.0 - cdl / CDT) * math.sin(2.0 * e) ** 2
    cx = -cdl_af * math.cos(e) / den
    cy = CDT * math.sin(e) / den
    q = 0.5 * RHO_AIR * Ua2
    X = cx * q * AF
    Y = -math.copysign(1.0, gam) * cy * q * AL
    xF = SL - 0.18 * (e - 0.5 * math.pi) * LOA
    return X, Y, Y * xF


def prop_revs(V, R0=None):
    R0 = R0_ if R0 is None else R0
    w = 1.0 - WP0
    a = K0 * DP ** 4
    b = K1 * DP ** 3 * V * w
    c = K2 * DP ** 2 * (V * w) ** 2 - 0.5 * L * D_DRAFT * V * V * R0 / (1.0 - TP)
    return (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)


def derivs(s, delta, nP, R0, wind, cur):
    x, y, psi, u, v, r = s
    U = math.sqrt(u * u + v * v)
    Uc = U if U > 0.1 else 0.1
    vp, rp = v / Uc, r * L / Uc
    beta = math.atan2(-v, u)
    q = 0.5 * RHO * L * D_DRAFT * Uc * Uc
    XH = q * (-R0 + XVV * vp * vp + XVR * vp * rp + XRR * rp * rp + XVVVV * vp ** 4)
    YH = q * (YV * vp + YR * rp + YVVV * vp ** 3 + YVVR * vp * vp * rp + YVRR * vp * rp * rp + YRRR * rp ** 3)
    NH = q * L * (NV * vp + NR * rp + NVVV * vp ** 3 + NVVR * vp * vp * rp + NVRR * vp * rp * rp + NRRR * rp ** 3)
    bP = beta - XP_ * rp
    c2 = C2_POS if bP > 0 else C2_NEG
    wfac = (1.0 - WP0) * (1.0 + (1.0 - math.exp(-C1 * abs(bP))) * (c2 - 1.0))
    J = u * wfac / (nP * DP)
    KT = K2 * J * J + K1 * J + K0
    XP = (1.0 - TP) * RHO * nP * nP * DP ** 4 * KT
    bR = beta - LR_ * rp
    vR = Uc * (GR_NEG if bR < 0 else GR_POS) * bR
    Jc = J if abs(J) > 1e-3 else 1e-3
    uR = EPS * u * wfac * math.sqrt(ETA * (1.0 + KAPPA * (math.sqrt(1.0 + 8.0 * KT / (math.pi * Jc * Jc)) - 1.0)) ** 2
                                    + (1.0 - ETA))
    aR = delta - math.atan2(vR, uR)
    FN = 0.5 * RHO * AR * (uR * uR + vR * vR) * FALPHA * math.sin(aR)
    sd, cd = math.sin(delta), math.cos(delta)
    X = XH + XP - (1.0 - TR) * FN * sd
    Y = YH - (1.0 + AH) * FN * cd
    N = NH - (_XR + AH * _XH) * FN * cd
    sp, cp = math.sin(psi), math.cos(psi)
    gx, gy = u * sp + v * cp + cur[0], u * cp - v * sp + cur[1]
    if wind is not None:
        ax, ay = wind[0] - gx, wind[1] - gy
        Xw, Yw, Nw = wind_force(ax * sp + ay * cp, ax * cp - ay * sp)
        X, Y, N = X + Xw, Y + Yw, N + Nw
    du = (X + _A22 * v * r + _A23 * r * r) / _A11
    b2, b3 = Y - _A11 * u * r, N - _A23 * u * r
    dv = (_A33 * b2 - _A23 * b3) / _DET
    dr = (_A22 * b3 - _A23 * b2) / _DET
    return (gx, gy, r, du, dv, dr)


def rk4(s, delta, nP, R0, wind, cur, h):
    k1 = derivs(s, delta, nP, R0, wind, cur)
    s2 = tuple(a + 0.5 * h * b for a, b in zip(s, k1))
    k2 = derivs(s2, delta, nP, R0, wind, cur)
    s3 = tuple(a + 0.5 * h * b for a, b in zip(s, k2))
    k3 = derivs(s3, delta, nP, R0, wind, cur)
    s4 = tuple(a + h * b for a, b in zip(s, k3))
    k4 = derivs(s4, delta, nP, R0, wind, cur)
    return tuple(a + h / 6.0 * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(s, k1, k2, k3, k4))


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class MMGShip:

    def __init__(self, x, y, psi, V, R0=None, wind=None, cur=(0.0, 0.0), h=0.5, nP=None):
        self.R0 = R0_ if R0 is None else R0
        self.s = (float(x), float(y), float(psi), float(V), 0.0, 0.0)
        self.delta = 0.0
        self.nP = prop_revs(V, self.R0) if nP is None else nP
        self.wind, self.cur, self.h = wind, cur, h
        self.t = 0.0

    def step(self, delta_cmd):
        dc = min(max(delta_cmd, -RUDDER_MAX), RUDDER_MAX)
        lim = RUDDER_RATE * self.h
        self.delta += min(max(dc - self.delta, -lim), lim)
        self.s = rk4(self.s, self.delta, self.nP, self.R0, self.wind, self.cur, self.h)
        self.t += self.h

    def ground_velocity(self):
        x, y, psi, u, v, r = self.s
        sp, cp = math.sin(psi), math.cos(psi)
        return u * sp + v * cp + self.cur[0], u * cp - v * sp + self.cur[1]


class PDAutopilot:

    def __init__(self, V, Kp_=None, Tp_=None, wn_prime=None, zeta=1.0):
        Kp_ = NOMOTO_KP_ if Kp_ is None else Kp_
        Tp_ = NOMOTO_TP_ if Tp_ is None else Tp_
        wn_prime = WN_PRIME if wn_prime is None else wn_prime
        K, T = Kp_ * V / L, Tp_ * L / V
        wn = wn_prime * V / L
        self.Kp, self.Kd = wn * wn * T / K, (2 * zeta * wn * T - 1.0) / K

    def __call__(self, psi_c, psi, r):
        return self.Kp * _wrap(psi_c - psi) - self.Kd * r


def env_draw(env_seed, split, i):
    rng = np.random.default_rng(np.random.SeedSequence([int(env_seed), zlib.crc32(split.encode()), int(i)]))
    return float(rng.uniform(0, 2 * np.pi)), float(rng.uniform(0, 2 * np.pi))


class PlantSpec:

    def __init__(self, kind, wind_ms=0.0, current_ms=0.0, env_seed=0):
        assert kind in ("nomoto", "mmg_kvlcc2"), kind
        if kind == "nomoto":
            assert wind_ms == 0 and current_ms == 0, "the Nomoto plant (E0) has no wind or current"
        self.kind, self.wind_ms, self.current_ms, self.env_seed = kind, float(wind_ms), float(current_ms), int(env_seed)

    def make(self, split, i, cfg):
        if self.kind == "nomoto":
            return NomotoPlant(cfg)
        wdir, cdir = env_draw(self.env_seed, split, i)
        return MMGPlant(self.wind_ms, wdir, self.current_ms, cdir)

    def meta(self):
        d = {"kind": self.kind, "wind_ms": self.wind_ms, "current_ms": self.current_ms, "env_seed": self.env_seed}
        if self.kind == "mmg_kvlcc2":
            d.update(ship="KVLCC2 full scale (Yasukawa & Yoshimura 2015)", R0_prime=R0_, nomoto_K_prime=NOMOTO_KP_,
                     nomoto_T_prime=NOMOTO_TP_, wn_prime=WN_PRIME, x_P_prime=XP_, rudder_max_deg=35.0,
                     rudder_rate_deg_s=1.76, rk4_step_s=0.5, windage={"AL": AL, "AF": AF, "sL": SL, "Loa": LOA})
        return d


class NomotoPlant:

    def __init__(self, cfg):
        self.cfg = cfg

    def reset(self, st, V):
        pass

    def step(self, st, psi_cmd, V_cmd, duration, sample_every):
        p, (x, y, psi, r, Vn) = simulate(st, [psi_cmd], duration, self.cfg, sample_every=sample_every, V_cmd=[V_cmd])
        return p[0], OwnState(float(x[0]), float(y[0]), float(psi[0]), float(r[0]), float(Vn[0]))

    def hold_course(self, st, psi_ref, V, duration, sample_every):
        p, _ = simulate(st, [psi_ref], duration, self.cfg, sample_every=sample_every, V_cmd=[V])
        return p[0]

    def metrics(self):
        return {}


class MMGPlant:

    def __init__(self, wind_ms, wind_from, current_ms, current_to):
        self.wind_ms, self.wind_from, self.current_ms, self.current_to = wind_ms, wind_from, current_ms, current_to
        to = wind_from + math.pi
        self.wind = (wind_ms * math.sin(to), wind_ms * math.cos(to)) if wind_ms > 0 else None
        self.cur = (current_ms * math.sin(current_to), current_ms * math.cos(current_to))

    def reset(self, st, V):
        self.V = V
        self.ship = MMGShip(st.x, st.y, st.psi, V, wind=self.wind, cur=self.cur)
        self.ap = PDAutopilot(V)
        self.max_delta = 0.0
        self.max_beta = 0.0

    def _run(self, ship, ap, psi_cmd, duration, sample_every, track=False):
        n = int(round(duration / ship.h))
        every = int(round(sample_every / ship.h))
        out = []
        for k in range(1, n + 1):
            s = ship.s
            ship.step(ap(psi_cmd, s[2], s[5]))
            if track:
                self.max_delta = max(self.max_delta, abs(ship.delta))
                self.max_beta = max(self.max_beta, abs(math.atan2(-ship.s[4], ship.s[3])))
            if k % every == 0:
                out.append((ship.s[0], ship.s[1]))
        return np.array(out)

    def step(self, st, psi_cmd, V_cmd, duration, sample_every):
        if V_cmd != self.V:
            self.ship.nP = prop_revs(V_cmd, self.ship.R0)
        pos = self._run(self.ship, self.ap, float(psi_cmd), duration, sample_every, track=True)
        x, y, psi, u, v, r = self.ship.s
        gx, gy = self.ship.ground_velocity()
        return pos, OwnState(float(x), float(y), float(psi % (2 * math.pi)), float(r), float(math.hypot(gx, gy)))

    def hold_course(self, st, psi_ref, V, duration, sample_every):
        ship = MMGShip(st.x, st.y, st.psi, V, wind=self.wind, cur=self.cur)
        return self._run(ship, PDAutopilot(V), float(psi_ref), duration, sample_every)

    def metrics(self):
        return {"max_abs_rudder_deg": math.degrees(self.max_delta), "max_abs_drift_deg": math.degrees(self.max_beta),
                "wind_from_deg": math.degrees(self.wind_from), "current_to_deg": math.degrees(self.current_to),
                "wind_ms": self.wind_ms, "current_ms": self.current_ms}

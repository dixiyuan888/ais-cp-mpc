"""Conformal prediction regions: per-step and union-bound regions, fixed-shape and sigma-adaptive joint tubes
(global or group-wise), near/far horizon split, uncalibrated Gaussian ellipses and coverage reports.
"""
import math

import numpy as np

from .geometry import along_cross


def split_quantile(scores, alpha):
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    k = math.ceil((n + 1) * (1 - alpha))
    return np.inf if k > n or n == 0 else s[k - 1]


def errors(pred, fut):
    d = fut - pred
    return d[..., 0], d[..., 1]


class PerStepCP:
    def __init__(self, alpha, mondrian=True, union_bound=False, min_group=50):
        self.alpha, self.mondrian, self.union_bound, self.min_group = alpha, mondrian, union_bound, min_group
        self.q, self.fallback = {}, []

    def fit(self, pred, fut, groups):
        ex, ey = errors(pred, fut)
        r = np.hypot(ex, ey)
        F = r.shape[1]
        a = self.alpha / F if self.union_bound else self.alpha
        self.q["__all__"] = np.array([split_quantile(r[:, t], a) for t in range(F)])
        if self.mondrian:
            for g in np.unique(groups):
                m = groups == g
                if m.sum() < self.min_group:
                    self.fallback.append(str(g))
                    self.q[g] = self.q["__all__"]
                else:
                    self.q[g] = np.array([split_quantile(r[m, t], a) for t in range(F)])
        return self

    def radii(self, groups):
        return np.stack([self.q.get(g, self.q["__all__"]) if self.mondrian else self.q["__all__"]
                         for g in groups])

    def evaluate(self, pred, fut, groups):
        ex, ey = errors(pred, fut)
        r = np.hypot(ex, ey)
        R = self.radii(groups)
        inside = r <= R
        return {"inside": inside, "area": np.pi * R ** 2}


class JointTubeCP:
    def __init__(self, alpha, mondrian=True, anisotropic=True, scale_level=None, min_group=50):
        self.alpha, self.mondrian, self.anisotropic, self.min_group = alpha, mondrian, anisotropic, min_group
        self.scale_level = 1 - alpha if scale_level is None else scale_level
        self.a, self.b, self.Q, self.fallback = {}, {}, {}, []

    def _ab(self, pred, fut, heading):
        ex, ey = errors(pred, fut)
        if self.anisotropic:
            ea, ec = along_cross(ex, ey, heading)
            return np.abs(ea), np.abs(ec)
        r = np.hypot(ex, ey)
        return r, r

    def _scales(self, A, C):
        a = np.maximum(np.quantile(A, self.scale_level, axis=0), 1.0)
        b = np.maximum(np.quantile(C, self.scale_level, axis=0), 1.0)
        return a, b

    def _score(self, A, C, a, b):
        return np.max(np.sqrt((A / a) ** 2 + (C / b) ** 2), axis=1)

    def fit(self, cal1, cal2):
        A1, C1 = self._ab(*cal1[:3])
        A2, C2 = self._ab(*cal2[:3])
        g1, g2 = cal1[3], cal2[3]
        self.a["__all__"], self.b["__all__"] = self._scales(A1, C1)
        self.Q["__all__"] = split_quantile(self._score(A2, C2, self.a["__all__"], self.b["__all__"]), self.alpha)
        if self.mondrian:
            for g in np.unique(np.concatenate([g1, g2])):
                m1, m2 = g1 == g, g2 == g
                if m1.sum() < self.min_group or m2.sum() < self.min_group:
                    self.fallback.append(str(g))
                    self.a[g], self.b[g], self.Q[g] = self.a["__all__"], self.b["__all__"], self.Q["__all__"]
                    continue
                self.a[g], self.b[g] = self._scales(A1[m1], C1[m1])
                self.Q[g] = split_quantile(self._score(A2[m2], C2[m2], self.a[g], self.b[g]), self.alpha)
        return self

    def axes(self, groups):
        key = lambda g: g if (self.mondrian and g in self.Q) else "__all__"
        sa = np.stack([self.Q[key(g)] * self.a[key(g)] for g in groups])
        sb = np.stack([self.Q[key(g)] * self.b[key(g)] for g in groups])
        return sa, sb

    def evaluate(self, pred, fut, heading, groups):
        A, C = self._ab(pred, fut, heading)
        sa, sb = self.axes(groups)
        inside = (A / sa) ** 2 + (C / sb) ** 2 <= 1.0
        return {"inside": inside, "area": np.pi * sa * sb}


class AdaptiveTubeCP:

    def __init__(self, alpha, mondrian=True, min_group=50, sigma_floor=1.0):
        self.alpha, self.mondrian, self.min_group, self.sigma_floor = alpha, mondrian, min_group, sigma_floor
        self.Q, self.fallback = {}, []

    def _parts(self, pred, fut, heading, sigma):
        ex, ey = errors(pred, fut)
        ea, ec = along_cross(ex, ey, heading)
        s = np.maximum(sigma, self.sigma_floor)
        return ea, ec, s

    def scores(self, pred, fut, heading, sigma):
        ea, ec, s = self._parts(pred, fut, heading, sigma)
        return np.max(np.hypot(ea / s[..., 0], ec / s[..., 1]), axis=1)

    def fit(self, pred, fut, heading, sigma, groups):
        S = self.scores(pred, fut, heading, sigma)
        self.Q["__all__"] = split_quantile(S, self.alpha)
        if self.mondrian:
            for g in np.unique(groups):
                m = groups == g
                if m.sum() < self.min_group:
                    self.fallback.append(str(g))
                    self.Q[g] = self.Q["__all__"]
                else:
                    self.Q[g] = split_quantile(S[m], self.alpha)
        return self

    def q_of(self, groups):
        return np.array([self.Q.get(g, self.Q["__all__"]) if self.mondrian else self.Q["__all__"]
                         for g in groups], dtype=float)

    def axes(self, sigma, groups):
        q = self.q_of(groups)[:, None]
        s = np.maximum(sigma, self.sigma_floor)
        return q * s[..., 0], q * s[..., 1]

    def evaluate(self, pred, fut, heading, sigma, groups):
        ea, ec, _ = self._parts(pred, fut, heading, sigma)
        sa, sb = self.axes(sigma, groups)
        inside = (ea / sa) ** 2 + (ec / sb) ** 2 <= 1.0
        return {"inside": inside, "area": np.pi * sa * sb}


class GaussianEllipse:

    def __init__(self, alpha, joint=False):
        self.alpha, self.joint, self.fallback = alpha, joint, []

    def evaluate(self, pred, fut, heading, sigma):
        F = pred.shape[1]
        a = self.alpha / F if self.joint else self.alpha
        k = math.sqrt(-2.0 * math.log(a))
        ex, ey = errors(pred, fut)
        ea, ec = along_cross(ex, ey, heading)
        sa, sb = k * sigma[..., 0], k * sigma[..., 1]
        inside = (ea / sa) ** 2 + (ec / sb) ** 2 <= 1.0
        return {"inside": inside, "area": np.pi * sa * sb}


def clopper_pearson(k, n, conf=0.95):
    if n == 0:
        return (np.nan, np.nan)
    from scipy.stats import beta
    lo = 0.0 if k == 0 else beta.ppf((1 - conf) / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - (1 - conf) / 2, k + 1, n - k)
    return float(lo), float(hi)


def coverage_report(inside, area, groups):
    rep = {}
    for g in ["__all__"] + sorted(set(groups.tolist())):
        m = np.ones(len(groups), bool) if g == "__all__" else groups == g
        n = int(m.sum())
        joint = int(inside[m].all(axis=1).sum())
        marg = inside[m].mean(axis=0) if n else np.array([])
        rep[g] = {"n": n,
                  "joint_cov": joint / n if n else np.nan, "joint_ci": clopper_pearson(joint, n),
                  "min_step_cov": float(marg.min()) if n else np.nan,
                  "mean_step_cov": float(marg.mean()) if n else np.nan,
                  "mean_area_m2": float(area[m].mean()) if n else np.nan,
                  "inf_area_frac": float(np.isinf(area[m]).mean()) if n else np.nan}
    return rep


class SplitHorizon:

    def __init__(self, near, far, n):
        self.near, self.far, self.n = near, far, n
        self.fallback = near.fallback + far.fallback

    @property
    def Q(self):
        return {"near": self.near.Q, "far": self.far.Q}

    def axes(self, *args):
        if len(args) == 2:
            sigma, groups = args
            a1, a2 = self.near.axes(sigma[:, :self.n], groups), self.far.axes(sigma[:, self.n:], groups)
        else:
            a1, a2 = self.near.axes(*args), self.far.axes(*args)
        return tuple(np.concatenate([x, y], 1) for x, y in zip(a1, a2))

    def evaluate(self, pred, fut, heading, *rest):
        n = self.n
        if len(rest) == 2:
            sigma, groups = rest
            e1 = self.near.evaluate(pred[:, :n], fut[:, :n], heading, sigma[:, :n], groups)
            e2 = self.far.evaluate(pred[:, n:], fut[:, n:], heading, sigma[:, n:], groups)
        else:
            groups, = rest
            e1 = self.near.evaluate(pred[:, :n], fut[:, :n], heading, groups)
            e2 = self.far.evaluate(pred[:, n:], fut[:, n:], heading, groups)
        return {k: np.concatenate([e1[k], e2[k]], 1) for k in ("inside", "area")}


def concat_perstep(near, far):
    out = PerStepCP(near.alpha, mondrian=near.mondrian, union_bound=near.union_bound, min_group=near.min_group)
    out.q = {g: np.concatenate([near.q[g], far.q.get(g, far.q["__all__"])]) for g in near.q}
    out.fallback = near.fallback + far.fallback
    return out

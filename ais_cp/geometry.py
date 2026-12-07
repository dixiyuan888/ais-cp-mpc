"""Local plane projection, velocities, bearings, CPA and heading-frame decomposition."""
import numpy as np

EARTH_R = 6371008.8


def project(lat, lon, ref_lat, ref_lon):
    k = np.pi / 180.0 * EARTH_R
    x = (np.asarray(lon) - ref_lon) * k * np.cos(np.radians(ref_lat))
    y = (np.asarray(lat) - ref_lat) * k
    return x, y


def velocity(sog, cog):
    return sog * np.sin(cog), sog * np.cos(cog)


def bearing(dx, dy):
    return np.mod(np.arctan2(dx, dy), 2 * np.pi)


def wrap_deg(a):
    return np.mod(a, 360.0)


def cpa(px, py, vx, vy):
    v2 = vx * vx + vy * vy
    with np.errstate(divide="ignore", invalid="ignore"):
        tcpa = np.where(v2 > 1e-9, -(px * vx + py * vy) / v2, np.inf)
    t = np.where(np.isfinite(tcpa), tcpa, 0.0)
    dcpa = np.hypot(px + vx * t, py + vy * t)
    return tcpa, dcpa


def along_cross(ex, ey, heading):
    h = np.asarray(heading)[..., None]
    ux, uy = np.sin(h), np.cos(h)
    wx, wy = np.cos(h), -np.sin(h)
    return ex * ux + ey * uy, ex * wx + ey * wy

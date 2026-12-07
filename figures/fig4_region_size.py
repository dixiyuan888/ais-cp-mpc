"""Fig. 4: size of the prediction regions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

MM = 1 / 25.4
DPI = 300
SPLITS = ("test", "xseason")
OURS, FIXED = "glstm/mondrian_tube_adaptive", "glstm/mondrian_tube_aniso"
C_OURS = "#0072B2"
LS = {"test": "-", "xseason": "--"}
SPLIT_NAME = {"test": "test (Jul 2025)", "xseason": "cross-season (Jan 2026)"}
ROWS = [("vs fixed shape", "Mean area, 0–10 min (H2)", ("H2", "area_ratio_ours_vs_fixed")),
        ("vs fixed shape", "Mean area, 0–5 min", ("H2", "secondary", "segments", "near")),
        ("vs fixed shape", "Mean area, 5–10 min", ("H2", "secondary", "segments", "far")),
        ("vs fixed shape", "Median area, 0–10 min", ("H2", "secondary", "median_ratio")),
        ("vs union-bound tube", "Mean area, 0–10 min (H5)", ("H5_region", "area_ratio", "mondrian_unionbound")),
        ("vs isotropic tube", "Mean area, 0–10 min (H5)", ("H5_region", "area_ratio", "mondrian_tube_iso"))]
DODGE = 0.13



def get(d, path):
    for k in path:
        d = d[k]
    return d


def fmt_log(x, _):
    return f"{x:g}"


def row_y():
    ys, heads, y, last = [], [], 0.0, None
    for head, _, _ in ROWS:
        if head != last:
            y += 0.0 if last is None else 0.5
            heads.append((head, y))
            y += 0.85
            last = head
        ys.append(y)
        y += 1.0
    return ys, heads, y - 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="runs/region_eval")
    ap.add_argument("--analysis", default="runs/analysis/analysis.json")
    ap.add_argument("--style", default=str(Path(__file__).resolve().parent / "paper.mplstyle"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plt.style.use(a.style)
    plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    J = json.load(open(a.analysis))

    fig = plt.figure(figsize=(190 * MM, 80 * MM), dpi=DPI)
    ax_a = fig.add_axes([0.085, 0.175, 0.355, 0.665])
    ax_b = fig.add_axes([0.685, 0.175, 0.29, 0.665])
    rows, summary = [], {}

    ax_a.set_xscale("log")
    ax_a.set_xlim(0.02, 100)
    ax_a.set_ylim(0, 1)
    ax_a.axvline(1.0, color="black", ls="--", lw=0.8, zorder=1)
    marks = {}
    for s in SPLITS:
        npz = Path(a.region) / f"per_sample_{s}.npz"
        z = np.load(npz, allow_pickle=False)
        ao, af = z[f"{OURS}/area"].astype(float), z[f"{FIXED}/area"].astype(float)
        if not (np.isfinite(ao).all() and np.isfinite(af).all() and (ao > 0).all() and (af > 0).all()):
            raise SystemExit(f"non-finite or non-positive area in {npz}")
        r = np.sort(ao / af)
        n = len(r)
        ax_a.step(r, np.arange(1, n + 1) / n, where="post", color=C_OURS, ls=LS[s], lw=1.1, zorder=2)
        frac = float(np.mean(ao < af))
        jfrac = J[s]["region"]["H2"]["secondary"]["median_ratio"]["frac_windows_a_smaller"]
        if abs(frac - jfrac) > 1e-12:
            raise SystemExit(f"share of smaller windows {frac} differs from the analysis output {jfrac}")
        ax_a.plot([1.0], [frac], ls="", marker="o", ms=3.6, mew=0.9, mec=C_OURS,
                  mfc=C_OURS if s == "test" else "white", zorder=3)
        marks[s] = frac
        q = np.quantile(r, [0.05, 0.25, 0.5, 0.75, 0.95])
        summary[s] = {"n_windows": n, "frac_ours_smaller": frac, "frac_from_analysis_json": jfrac,
                      "ratio_quantiles_5_25_50_75_95": q.tolist(), "ratio_min": float(r[0]), "ratio_max": float(r[-1]),
                      "input": str(npz), "keys": [f"{OURS}/area", f"{FIXED}/area"]}
        rows.append({"panel": "a", "split": s, "row": "share of windows with ratio < 1", "value": frac,
                     "ci_day_lo": "", "ci_day_hi": "", "y_data": frac, "x_data": 1.0,
                     "source": f"{npz}::{OURS}/area < {FIXED}/area (= {a.analysis}::{s}.region.H2.secondary."
                               f"median_ratio.frac_windows_a_smaller)"})
    ax_a.annotate(f"ours smaller in\n{marks['test']:.1%} (test) and\n{marks['xseason']:.1%} (cross-season)\nof windows",
                  xy=(1.0, marks["test"]), xytext=(0.025, 0.86), ha="left", va="center", fontsize=8,
                  arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3", shrinkA=2, shrinkB=3), zorder=4)
    ax_a.text(1.0, 0.03, " equal area", ha="left", va="bottom", fontsize=8)
    ax_a.xaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
    ax_a.xaxis.set_major_formatter(FuncFormatter(fmt_log))
    ax_a.xaxis.set_minor_locator(NullLocator())
    ax_a.set_xlabel("Per-window area ratio, ours / fixed shape")
    ax_a.set_ylabel("Cumulative share of windows")
    ax_a.text(-0.2, 1.02, "(a)", transform=ax_a.transAxes, fontweight="bold", va="bottom", ha="left")

    ys, heads, ymax = row_y()
    ax_b.set_xscale("log")
    xlim = (0.08, 4.0)
    ax_b.set_xlim(*xlim)
    ax_b.set_ylim(ymax + 0.6, -0.6)
    ax_b.axvline(1.0, color="black", ls="--", lw=0.8, zorder=1)
    for (head, label, path), y0 in zip(ROWS, ys):
        for k, s in enumerate(SPLITS):
            v = get(J[s]["region"], path)
            lo, hi = v["ci_day"]
            if not (xlim[0] <= lo and hi <= xlim[1]):
                raise SystemExit(f"interval outside axis range: {s} {path} [{lo}, {hi}]")
            y = y0 + (k - 0.5) * 2 * DODGE
            ax_b.plot([lo, hi], [y, y], color=C_OURS, lw=0.9, solid_capstyle="butt", zorder=2)
            ax_b.plot([v["ratio"]], [y], ls="", marker="o", ms=3.6, mew=0.9, mec=C_OURS,
                      mfc=C_OURS if s == "test" else "white", zorder=3)
            rows.append({"panel": "b", "split": s, "row": f"{head}: {label}", "value": v["ratio"], "ci_day_lo": lo,
                         "ci_day_hi": hi, "y_data": round(y, 3), "x_data": v["ratio"],
                         "source": f"{a.analysis}::{s}.region.{'.'.join(path)}"})
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([lab for _, lab, _ in ROWS], fontsize=9)
    ax_b.tick_params(axis="y", length=0)
    for head, yh in heads:
        ax_b.text(-0.03, yh, head, transform=ax_b.get_yaxis_transform(), ha="right", va="center", fontsize=9,
                  fontstyle="italic")
    ax_b.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2]))
    ax_b.xaxis.set_major_formatter(FuncFormatter(fmt_log))
    ax_b.xaxis.set_minor_locator(NullLocator())
    ax_b.set_xlabel("Area ratio, ours / comparator")
    ax_b.text(0.95, heads[0][1], "ours smaller ←", ha="right", va="center", fontsize=7.5, color="0.3")
    ax_b.text(1.05, heads[0][1], "→ ours larger", ha="left", va="center", fontsize=7.5, color="0.3")
    fig.text(0.475, ax_b.get_position().y1 + 0.013, "(b)", fontweight="bold", va="bottom", ha="left")

    h = [Line2D([], [], color=C_OURS, ls=LS["test"], lw=1.1, marker="o", ms=4, label=SPLIT_NAME["test"]),
         Line2D([], [], color=C_OURS, ls=LS["xseason"], lw=1.1, marker="o", ms=4, mfc="white", mew=0.9,
                label=SPLIT_NAME["xseason"])]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.08, 0.995), ncol=2, frameon=False, fontsize=9,
               handletextpad=0.4, columnspacing=1.5, handlelength=2.2)

    stem = "fig4_region_size"
    fig.savefig(out / f"{stem}.svg")
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png", dpi=DPI)
    plt.close(fig)

    with open(out / "fig4_values.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(summary, open(out / "fig4_ecdf_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()

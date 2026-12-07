"""Fig. S1: head-on coverage per day."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MM = 1 / 25.4
DPI = 300
Z = 1.959963984540054
SPLITS = ("test", "xseason")
METHODS = ("global_tube_adaptive", "mondrian_tube_adaptive")
COLOUR = {"global_tube_adaptive": "#E69F00", "mondrian_tube_adaptive": "#0072B2"}
MARKER = {"global_tube_adaptive": "s", "mondrian_tube_adaptive": "o"}
NAME = {"global_tube_adaptive": "Global CP", "mondrian_tube_adaptive": "Group-wise σ-adaptive (ours)"}
SEG = {"near": ("Joint coverage, 0–5 min", 0.95, (0.70, 1.02), [0.70, 0.80, 0.90, 1.00]),
       "far": ("Joint coverage, 5–10 min", 0.50, (0.15, 0.95), [0.2, 0.4, 0.6, 0.8])}
DODGE = 0.17
GAP = 2.6
MONTH = {"test": "July 2025 (test)", "xseason": "January 2026 (cross-season)"}



def wilson(k, n):
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return c - h, c + h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="runs/secondary_tables/secondary_tables.json")
    ap.add_argument("--style", default=str(Path(__file__).resolve().parent / "paper.mplstyle"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plt.style.use(a.style)
    plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T = json.load(open(a.tables))

    days = {s: T[s]["ho_per_day"]["days"] for s in SPLITS}
    assert all(len(days[s]) == 14 for s in SPLITS)
    xs = {"test": [float(i) for i in range(14)], "xseason": [14 - 1 + GAP + i for i in range(14)]}

    fig = plt.figure(figsize=(190 * MM, 124 * MM), dpi=DPI)
    axes = {"near": fig.add_axes([0.085, 0.555, 0.85, 0.31]), "far": fig.add_axes([0.085, 0.165, 0.85, 0.31])}
    rows, pooled = [], []
    for seg, ax in axes.items():
        ylab, ref, ylim, yt = SEG[seg]
        ax.set_ylim(*ylim)
        ax.set_yticks(yt)
        ax.set_xlim(-0.8, xs["xseason"][-1] + 2.2)
        ax.axhline(ref, color="black", ls="--", lw=0.8, zorder=1)
        ax.set_ylabel(ylab)
        for s in SPLITS:
            filled = s == "test"
            for j, m in enumerate(METHODS):
                ksum = nsum = 0
                for i, d in enumerate(days[s]):
                    n, cov = d["n"], d[f"{m}/{seg}"]
                    k = round(cov * n)
                    assert abs(cov * n - k) < 1e-6, (s, d["day"], m, seg)
                    ksum, nsum = ksum + k, nsum + n
                    lo, hi = wilson(k, n)
                    if not (ylim[0] <= lo and hi <= ylim[1]):
                        raise SystemExit(f"interval outside axis: {s} {d['day']} {m} {seg} [{lo}, {hi}]")
                    x = xs[s][i] + (j - 0.5) * 2 * DODGE
                    ax.plot([x, x], [lo, hi], color=COLOUR[m], lw=0.8, solid_capstyle="butt", zorder=2)
                    ax.plot([x], [cov], ls="", marker=MARKER[m], ms=3.4, mew=0.8, mec=COLOUR[m],
                            mfc=COLOUR[m] if filled else "white", zorder=3)
                    rows.append({"panel": "a" if seg == "near" else "b", "segment": seg, "split": s, "day": d["day"],
                                 "method": m, "n": n, "k": k, "cov": cov, "wilson_lo": lo, "wilson_hi": hi,
                                 "x_data": round(x, 3),
                                 "source": f"{a.tables}::{s}.ho_per_day.days[{i}].{m}/{seg}"})
                pc = ksum / nsum
                x0, x1 = xs[s][0] - 0.45, xs[s][-1] + 0.45
                ax.plot([x0, x1], [pc, pc], color=COLOUR[m], lw=0.9, ls=":", zorder=1.5)
                ax.text(x1 + 0.15, pc, f"{pc:.3f}", ha="left", va="center", fontsize=7.5, color=COLOUR[m])
                pooled.append({"segment": seg, "split": s, "method": m, "k": ksum, "n": nsum, "pooled_cov": pc})
        ax.set_xticks(xs["test"] + xs["xseason"])
        if seg == "near":
            ax.set_xticklabels([])
        else:
            ax.set_xticklabels([str(int(d["day"][-2:])) for s in SPLITS for d in days[s]], fontsize=8)
            trans = ax.get_xaxis_transform()
            ax.text(-1.0, -0.19, "n", transform=trans, ha="right", va="center", fontsize=7.5, color="0.35",
                    style="italic")
            for s in SPLITS:
                for x, d in zip(xs[s], days[s]):
                    ax.text(x, -0.19, str(d["n"]), transform=trans, ha="center", va="center", fontsize=7,
                            color="0.35")
                ax.text((xs[s][0] + xs[s][-1]) / 2, -0.33, MONTH[s], transform=trans, ha="center", va="center",
                        fontsize=9)
        ax.text(-0.075, 1.02, "(a)" if seg == "near" else "(b)", transform=ax.transAxes, fontweight="bold",
                va="bottom", ha="left")

    h = [Line2D([], [], marker="s", ls="", ms=4, color=COLOUR["global_tube_adaptive"], label=NAME["global_tube_adaptive"]),
         Line2D([], [], marker="o", ls="", ms=4, color=COLOUR["mondrian_tube_adaptive"], label=NAME["mondrian_tube_adaptive"]),
         Line2D([], [], marker="o", ls="", ms=4, color="black", label="test"),
         Line2D([], [], marker="o", ls="", ms=4, mfc="white", mew=0.9, color="black", label="cross-season"),
         Line2D([], [], color="0.3", lw=0.8, label="95% Wilson interval"),
         Line2D([], [], color="0.3", lw=0.9, ls=":", label="pooled over 14 days"),
         Line2D([], [], color="black", lw=0.8, ls="--", label="target (0.95 near, 0.50 far)")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.075, 0.998), ncol=4, frameon=False, fontsize=8.5,
               handletextpad=0.3, columnspacing=1.6, handlelength=1.8)

    stem = "figS1_ho_per_day"
    fig.savefig(out / f"{stem}.svg")
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png", dpi=DPI)
    plt.close(fig)

    with open(out / "figS1_values.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out / "figS1_pooled.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pooled[0].keys()))
        w.writeheader()
        w.writerows(pooled)


if __name__ == "__main__":
    main()

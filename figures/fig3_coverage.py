"""Fig. 3: joint coverage of the prediction regions by encounter group."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

MM = 1 / 25.4
DPI = 300
SPLITS = ("test", "xseason")
METHODS = ("global_tube_adaptive", "mondrian_tube_adaptive")
GROUPS = ("__all__", "HO", "CR_standon", "CR_giveway", "OT_overtaken", "OT_overtaking", "PASS")
LABELS = {"__all__": "All groups", "HO": "Head-on", "CR_standon": "Crossing, target stand-on",
          "CR_giveway": "Crossing, target give-way", "OT_overtaken": "Overtaking, target overtaken",
          "OT_overtaking": "Overtaking, target overtaking", "PASS": "Passing"}
COLOUR = {"global_tube_adaptive": "#E69F00", "mondrian_tube_adaptive": "#0072B2"}
MARKER = {"global_tube_adaptive": "s", "mondrian_tube_adaptive": "o"}
NAME = {"global_tube_adaptive": "Global CP", "mondrian_tube_adaptive": "Group-wise σ-adaptive (ours)"}
SPLIT_NAME = {"test": "test (Jul 2025)", "xseason": "cross-season (Jan 2026)"}
SEG = {"near": ("Joint coverage, 0–5 min", (0.90, 1.00), 0.95, [0.90, 0.92, 0.94, 0.96, 0.98, 1.00]),
       "far": ("Joint coverage, 5–10 min", (0.35, 0.75), 0.50, [0.4, 0.5, 0.6, 0.7])}
SLOTS = [(m, s) for m in METHODS for s in SPLITS]
DODGE = 0.18
CALLOUTS = [("near", "test", "mondrian_tube_adaptive", "HO", (0.902, 1.0), "left", "test: upper CI {u:.4f}"),
            ("far", "xseason", "mondrian_tube_adaptive", "CR_standon", (0.53, 3.0), "left", "cross-season: upper CI {u:.4f}")]


def ypos():
    return {g: (0.0 if i == 0 else 0.5 + i) for i, g in enumerate(GROUPS)}


def slot_y(g, m, s):
    k = SLOTS.index((m, s))
    return ypos()[g] + (k - (len(SLOTS) - 1) / 2) * DODGE



def panel(ax, J, seg, letter, ylabels, src, rows):
    label, xlim, ref, ticks = SEG[seg]
    Y = ypos()
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.set_ylim(max(Y.values()) + 0.7, -0.7)
    ax.axvline(ref, color="black", ls="--", lw=0.8, zorder=1)
    ax.text(ref, 0.75, f" target {ref:.2f}", ha="left", va="center", fontsize=8)
    for m, s in SLOTS:
        for g in GROUPS:
            v = J[s]["region"]["H1"]["segments"][m][seg][g]
            lo, hi = v["ci_day"]
            if not (xlim[0] <= lo and hi <= xlim[1]):
                raise SystemExit(f"interval outside axis range: {s} {m} {seg} {g} [{lo}, {hi}] vs {xlim}")
            y = slot_y(g, m, s)
            ax.plot([lo, hi], [y, y], color=COLOUR[m], lw=0.9, solid_capstyle="butt", zorder=2)
            ax.plot([v["cov"]], [y], ls="", marker=MARKER[m], ms=3.6, mew=0.9, mec=COLOUR[m],
                    mfc=COLOUR[m] if s == "test" else "white", zorder=3)
            rows.append({"panel": letter, "segment": seg, "split": s, "method": m, "group": g, "n": v["n"],
                         "cov": v["cov"], "ci_day_lo": lo, "ci_day_hi": hi, "y_data": round(y, 3),
                         "source": f"{src}::{s}.region.H1.segments.{m}.{seg}.{g}"})
    for cseg, s, m, g, xy, ha, fmt in CALLOUTS:
        if cseg != seg:
            continue
        u = J[s]["region"]["H1"]["segments"][m][seg][g]["ci_day"][1]
        ax.annotate(fmt.format(u=u), xy=(u, slot_y(g, m, s)), xytext=xy, ha=ha, va="center", fontsize=7.5,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3", shrinkA=1, shrinkB=1.5), zorder=4)
    ax.set_yticks([Y[g] for g in GROUPS])
    ax.set_yticklabels([LABELS[g] for g in GROUPS] if ylabels else [])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(label)
    ax.text(-0.62 if ylabels else -0.02, 1.02, f"({letter})", transform=ax.transAxes, fontweight="bold",
            va="bottom", ha="left")


def main():
    ap = argparse.ArgumentParser()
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

    fig = plt.figure(figsize=(190 * MM, 88 * MM), dpi=DPI)
    ax_a = fig.add_axes([0.255, 0.17, 0.33, 0.68])
    ax_b = fig.add_axes([0.635, 0.17, 0.33, 0.68])
    rows = []
    panel(ax_a, J, "near", "a", True, a.analysis, rows)
    panel(ax_b, J, "far", "b", False, a.analysis, rows)
    h = [Line2D([], [], marker="s", ls="", ms=4, color=COLOUR["global_tube_adaptive"], label=NAME["global_tube_adaptive"]),
         Line2D([], [], marker="o", ls="", ms=4, color=COLOUR["mondrian_tube_adaptive"], label=NAME["mondrian_tube_adaptive"]),
         Line2D([], [], marker="o", ls="", ms=4, color="black", label=SPLIT_NAME["test"]),
         Line2D([], [], marker="o", ls="", ms=4, mfc="white", mew=0.9, color="black", label=SPLIT_NAME["xseason"])]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.56, 0.995), ncol=4, frameon=False, fontsize=9,
               handletextpad=0.3, columnspacing=1.2)

    stem = "fig3_group_coverage"
    fig.savefig(out / f"{stem}.svg")
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png", dpi=DPI)
    plt.close(fig)

    with open(out / "fig3_values.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

"""Fig. S2: calibration at random replanning steps versus at encounter onset."""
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
METHODS = ("cp_mondrian_onset", "cp_mondrian")
ROWS = ("__all__", "CR_standon", "HO", "OT_overtaken", "PASS")
LABELS = {"__all__": "All encounters", "CR_standon": "Crossing\n(own ship gives way)", "HO": "Head-on",
          "OT_overtaken": "Overtaking\n(own ship overtakes)", "PASS": "Passing"}
COLOUR = {"cp_mondrian": "#0072B2", "cp_mondrian_onset": "#56B4E9"}
MARKER = {"cp_mondrian": "o", "cp_mondrian_onset": "P"}
NAME = {"cp_mondrian": "Ours (random calibration windows)",
        "cp_mondrian_onset": "Ours, calibrated at detection time only (ablation)"}
SEG = {"near": ("Closed-loop joint coverage, 0–5 min", (0.92, 0.98), 0.95, [0.92, 0.94, 0.96, 0.98]),
       "far": ("Closed-loop joint coverage, 5–10 min", (0.40, 0.65), 0.50, [0.40, 0.45, 0.50, 0.55, 0.60, 0.65])}
SLOTS = [(m, s) for m in METHODS for s in SPLITS]
DODGE = 0.18


def ypos():
    return {g: (0.0 if i == 0 else 0.4 + 1.1 * i) for i, g in enumerate(ROWS)}


def slot_y(g, m, s):
    return ypos()[g] + (SLOTS.index((m, s)) - (len(SLOTS) - 1) / 2) * DODGE



def panel(ax, T, seg, letter, ylabels, src, rows):
    label, xlim, ref, ticks = SEG[seg]
    Y = ypos()
    ax.set_xlim(*xlim)
    ax.set_xticks(ticks)
    ax.set_ylim(max(Y.values()) + 0.7, -0.75)
    ax.axvline(ref, color="black", ls="--", lw=0.8, zorder=1)
    ax.text(ref, -0.62, f" target {ref:.2f}", ha="left", va="center", fontsize=8)
    for m, s in SLOTS:
        for g in ROWS:
            v = T[s]["detection_time"]["all_windows"][m][seg][g]
            lo, hi = v["ci_day"]
            if not (xlim[0] <= lo and hi <= xlim[1]):
                raise SystemExit(f"interval outside axis range: {s} {m} {seg} {g} [{lo}, {hi}] vs {xlim}")
            y = slot_y(g, m, s)
            ax.plot([lo, hi], [y, y], color=COLOUR[m], lw=0.9, solid_capstyle="butt", zorder=2)
            ax.plot([v["cov"]], [y], ls="", marker=MARKER[m], ms=4.0 if m == "cp_mondrian_onset" else 3.6,
                    mew=0.9, mec=COLOUR[m], mfc=COLOUR[m] if s == "test" else "white", zorder=3)
            rows.append({"panel": letter, "segment": seg, "split": s, "method": m, "group": g, "n": v["n"],
                         "cov": v["cov"], "ci_day_lo": lo, "ci_day_hi": hi, "y_data": round(y, 3),
                         "source": f"{src}::{s}.detection_time.all_windows.{m}.{seg}.{g}"})
    ax.set_yticks([Y[g] for g in ROWS])
    ax.set_yticklabels([LABELS[g] for g in ROWS] if ylabels else [], linespacing=1.0)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(label)
    ax.text(-0.62 if ylabels else -0.02, 1.02, f"({letter})", transform=ax.transAxes, fontweight="bold",
            va="bottom", ha="left")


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

    fig = plt.figure(figsize=(190 * MM, 92 * MM), dpi=DPI)
    ax_a = fig.add_axes([0.25, 0.155, 0.325, 0.67])
    ax_b = fig.add_axes([0.645, 0.155, 0.325, 0.67])
    rows = []
    panel(ax_a, T, "near", "a", True, a.tables, rows)
    panel(ax_b, T, "far", "b", False, a.tables, rows)
    h = [Line2D([], [], marker=MARKER["cp_mondrian_onset"], ls="", ms=4.4, color=COLOUR["cp_mondrian_onset"],
                label=NAME["cp_mondrian_onset"]),
         Line2D([], [], marker="o", ls="", ms=4, color=COLOUR["cp_mondrian"], label=NAME["cp_mondrian"]),
         Line2D([], [], marker="o", ls="", ms=4, color="black", label="test (Jul 2025)"),
         Line2D([], [], marker="o", ls="", ms=4, mfc="white", mew=0.9, color="black", label="cross-season (Jan 2026)")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.02, 0.998), ncol=2, frameon=False, fontsize=8.5,
               handletextpad=0.3, columnspacing=2.0)

    stem = "figS2_onset_calibration"
    fig.savefig(out / f"{stem}.svg")
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png", dpi=DPI)
    plt.close(fig)

    with open(out / "figS2_values.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

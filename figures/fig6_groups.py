"""Fig. 6: planning results by encounter group."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.main_analysis import LATE_START_S, OURS, PLAN_GROUPS, block_bootstrap

MM = 1 / 25.4
DPI = 300
SPLITS = ("test", "xseason")
SPLIT_NAME = {"test": "test (Jul 2025)", "xseason": "cross-season (Jan 2026)"}
ROWS = ("__all__",) + PLAN_GROUPS
LABELS = {"__all__": "All encounters", "CR_standon": "Crossing\n(own ship gives way)", "HO": "Head-on",
          "OT_overtaken": "Overtaking\n(own ship overtakes)", "PASS": "Passing"}
DIFF = (("cp_global_adaptive", "ours − global CP", "#E69F00", "s"),
        ("cp_mondrian_fixed", "ours − fixed shape", "#009E73", "D"))
RATE = (("point_dsafe", r"Point + $d_{\mathrm{safe}}$", "#404040", "^"), ("cp_global_adaptive", "Global CP", "#E69F00", "s"),
        (OURS, "Ours", "#0072B2", "o"), ("oracle_point_dsafe", "Perfect prediction", "#000000", "*"))
DODGE = 0.17



def ypos():
    return {g: (0.0 if i == 0 else 0.4 + 1.1 * i) for i, g in enumerate(ROWS)}


def slot(k, n):
    return (k - (n - 1) / 2) * DODGE


def load(B, s):
    main = [r for r in B["results"][s]["rows"] if r["tcpa0_s"] >= LATE_START_S]
    by = {}
    for r in main:
        by.setdefault(r["method"], {})[r["episode"]] = r
    return by


def episodes(by, g):
    return sorted(e for e, r in by[OURS].items() if g == "__all__" or r["group"] == g)


def close(a, b, what):
    if abs(a - b) > 1e-9 * max(1.0, abs(b)):
        raise SystemExit(f"cross-check failed for {what}: {a} vs {b}")


def setup(ax, xlim, letter, title, ylabels, Y):
    ax.set_xlim(*xlim)
    ax.set_ylim(max(Y.values()) + 0.6, -0.6)
    ax.set_yticks([Y[g] for g in ROWS])
    ax.set_yticklabels([LABELS[g] for g in ROWS] if ylabels else [])
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=10, pad=4)
    ax.text(-0.04 if not ylabels else -0.62, 1.03, f"({letter})", transform=ax.transAxes, fontweight="bold",
            va="bottom", ha="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="runs/batch/batch.json")
    ap.add_argument("--tables", default="runs/secondary_tables/secondary_tables.json")
    ap.add_argument("--analysis", default="runs/analysis/analysis.json")
    ap.add_argument("--style", default=str(Path(__file__).resolve().parent / "paper.mplstyle"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plt.style.use(a.style)
    plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    B = json.load(open(a.batch))
    T = json.load(open(a.tables))
    J = json.load(open(a.analysis))
    Y = ypos()

    fig = plt.figure(figsize=(190 * MM, 100 * MM), dpi=DPI)
    ax_a = fig.add_axes([0.215, 0.15, 0.28, 0.66])
    ax_b = fig.add_axes([0.545, 0.15, 0.20, 0.66])
    ax_c = fig.add_axes([0.785, 0.15, 0.20, 0.66])
    setup(ax_a, (-150, 50), "a", "Lost progress,\npaired difference", True, Y)
    setup(ax_b, (-2, 60), "b", "test\n(Jul 2025)", False, Y)
    setup(ax_c, (-2, 60), "c", "cross-season\n(Jan 2026)", False, Y)
    for ax in (ax_b, ax_c):
        ax.set_xticks([0, 20, 40, 60])
    ax_a.axvline(0, color="black", ls="--", lw=0.8, zorder=1)
    rows = []

    for s in SPLITS:
        by = load(B, s)
        conf = {c["other"]: c for c in J[s]["planning"]["confirmatory"]}
        for g in ROWS:
            eps = episodes(by, g)
            day = np.array([by[OURS][e]["day"] for e in eps])
            ours_lost = np.array([by[OURS][e]["lost_progress_m"] for e in eps])
            for k, (m, lab, col, mk) in enumerate(DIFF):
                d = ours_lost - np.array([by[m][e]["lost_progress_m"] for e in eps])
                mean = float(d.mean())
                ref = conf[m]["mean_diff"] if g == "__all__" else T[s]["by_group"][g]["paired"][f"vs_{m}_lost"]["mean_diff"]
                close(mean, ref, f"{s} {g} mean diff vs {m}")
                lo, hi = block_bootstrap(day, lambda idx, d=d: d[idx].mean())
                y = Y[g] + slot(2 * k + SPLITS.index(s), 4)
                ax_a.plot([lo, hi], [y, y], color=col, lw=0.9, solid_capstyle="butt", zorder=2)
                ax_a.plot([mean], [y], ls="", marker=mk, ms=4 if mk == "D" else 4.3, mew=0.9, mec=col,
                          mfc=col if s == "test" else "white", zorder=3)
                rows.append({"panel": "a", "split": s, "group": g, "series": f"ours-{m}", "n": len(eps), "value": mean,
                             "ci_day_lo": lo, "ci_day_hi": hi, "count": "", "y_data": round(y, 3),
                             "source": f"{a.batch}::results.{s}.rows (main, paired by episode)"})
            ax = ax_b if s == "test" else ax_c
            for k, (m, lab, col, mk) in enumerate(RATE):
                cnt = int(sum(by[m][e]["viol_dsafe"] for e in eps))
                ref = (J[s]["planning"]["secondary"][m]["n_viol_dsafe"] if g == "__all__"
                       else T[s]["by_group"][g]["methods"][m]["n_viol_dsafe"])
                if cnt != ref:
                    raise SystemExit(f"cross-check failed for {s} {g} {m} count: {cnt} vs {ref}")
                rate = cnt / len(eps) * 1000.0
                y = Y[g] + slot(k, 4)
                ax.plot([rate], [y], ls="", marker=mk, ms=7 if mk == "*" else 4.3, mew=0.9, mec=col,
                        mfc=col if s == "test" else "white", zorder=3)
                ax.plot([0, rate], [y, y], color="0.85", lw=0.5, zorder=1)
                rows.append({"panel": "b" if s == "test" else "c", "split": s, "group": g, "series": m, "n": len(eps),
                             "value": rate, "ci_day_lo": "", "ci_day_hi": "", "count": cnt, "y_data": round(y, 3),
                             "source": f"{a.batch}::results.{s}.rows (main, viol_dsafe)"})

    lo_all = min(r["ci_day_lo"] for r in rows if r["panel"] == "a")
    hi_all = max(r["ci_day_hi"] for r in rows if r["panel"] == "a")
    if lo_all < -150 or hi_all > 50:
        raise SystemExit(f"panel a interval outside axis: {lo_all}, {hi_all}")
    if max(r["value"] for r in rows if r["panel"] in "bc") > 60:
        raise SystemExit("panel b/c value outside axis")
    ax_a.set_xlabel("Mean difference per encounter (m)")
    ax_a.text(-3, max(Y.values()) + 0.48, "← ours less", ha="right", va="center", fontsize=7.5, color="0.3")
    ax_a.text(3, max(Y.values()) + 0.48, "ours more →", ha="left", va="center", fontsize=7.5, color="0.3")
    for ax in (ax_b, ax_c):
        ax.set_xlabel(r"Entered $d_{\mathrm{safe}}$ (‰)")

    ha = [Line2D([], [], color=c, marker=mk, ls="", ms=4.3, mew=0.9, label=lab) for _, lab, c, mk in DIFF]
    ha += [Line2D([], [], color="black", marker="o", ls="", ms=4.3, label="test"),
           Line2D([], [], color="black", marker="o", ls="", ms=4.3, mfc="white", mew=0.9, label="cross-season")]
    fig.legend(handles=ha, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=2, frameon=False, fontsize=8.5,
               handletextpad=0.3, columnspacing=1.0)
    hb = [Line2D([], [], color=c, marker=mk, ls="", ms=7 if mk == "*" else 4.3, mew=0.9, label=lab)
          for _, lab, c, mk in RATE]
    fig.legend(handles=hb, loc="upper left", bbox_to_anchor=(0.54, 0.995), ncol=2, frameon=False, fontsize=8.5,
               handletextpad=0.3, columnspacing=1.0)

    stem = "fig6_group_breakdown"
    fig.savefig(out / f"{stem}.svg")
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png", dpi=DPI)
    plt.close(fig)

    with open(out / "fig6_values.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

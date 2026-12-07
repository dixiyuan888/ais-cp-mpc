"""Fig. 7: robustness of the planning results to the sensitivity settings."""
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
OURS = "cp_mondrian_adaptive"
RUNS = [(None, "Main analysis", "main"),
        ("sens_alpha001", "S1  α = 0.01", "S1"), ("sens_alpha010", "S1  α = 0.10", "S1"),
        ("sens_dsafe015", r"S2  $d_{\mathrm{safe}}$ 0.15 n mile", "S2"), ("sens_dsafe050", r"S2  $d_{\mathrm{safe}}$ 0.50 n mile", "S2"),
        ("sens_ho10", "S3  head-on sector ±10°", "S3"),
        ("sens_minalt30", "S4  min. alteration 30°", "S4"),
        ("sens_wseed1", "S5  window seed 1", "S5"), ("sens_wseed2", "S5  window seed 2", "S5"),
        ("sens_agile", "S6  agile ship (K 0.06, T 20)", "S6"),
        ("sens_gtrans", "S8  Transformer predictor", "S8")]
C_POINT, C_GAUSS, C_FIXED, C_GLOBAL = "#404040", "#999999", "#009E73", "#E69F00"
DODGE = 0.16



def ypos():
    ys, y, last = [], 0.0, None
    for _, _, fam in RUNS:
        if last is not None:
            y += 1.0 if fam == last else 1.45
        ys.append(y)
        last = fam
    return ys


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
    ys = ypos()

    fig = plt.figure(figsize=(190 * MM, 105 * MM), dpi=DPI)
    axes = {"a": fig.add_axes([0.255, 0.13, 0.22, 0.70]), "b": fig.add_axes([0.51, 0.13, 0.22, 0.70]),
            "c": fig.add_axes([0.765, 0.13, 0.22, 0.70])}
    spec = {"a": ("$d_{\\mathrm{safe}}$ entries,\nours / point + $d_{\\mathrm{safe}}$", "Ratio", (0.2, 1.2), 1.0, [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]),
            "b": ("Lost progress,\nours vs fixed shape", "Relative difference (%)", (-60, 10), 0.0, [-60, -40, -20, 0]),
            "c": ("Lost progress,\nours − global CP", "Difference (m)", (-20, 5), 0.0, [-20, -15, -10, -5, 0, 5])}
    for k, ax in axes.items():
        title, xl, xlim, ref, ticks = spec[k]
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks)
        ax.set_ylim(ys[-1] + 0.7, -0.7)
        ax.axvline(ref, color="black", ls="--", lw=0.8, zorder=1)
        ax.set_yticks(ys)
        ax.set_yticklabels([lab for _, lab, _ in RUNS] if k == "a" else [])
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, pad=4, linespacing=1.1)
        ax.set_xlabel(xl)
        ax.text(-1.05 if k == "a" else -0.06, 1.1, f"({k})", transform=ax.transAxes, fontweight="bold",
                va="bottom", ha="left")
    axes["a"].get_yticklabels()[0].set_fontweight("bold")

    rows = []
    for (run, label, fam), y0 in zip(RUNS, ys):
        for i, s in enumerate(SPLITS):
            src = J[s]["planning"]["secondary"] if run is None else J[s]["sensitivity"][run]
            path = f"{s}.planning.secondary" if run is None else f"{s}.sensitivity.{run}"
            y = y0 + (i - 0.5) * 2 * DODGE
            ours = src[OURS]
            filled = s == "test"

            def mark(ax, x, col, mk, key, comp, val_kind):
                ax.plot([x], [y], ls="", marker=mk, ms=4.6 if mk != "D" else 4.0, mew=0.9, mec=col,
                        mfc=col if filled else "white", zorder=3)
                ax.plot([spec[key][3], x], [y, y], color="0.85", lw=0.5, zorder=1)
                rows.append({"panel": key, "split": s, "row": label, "comparator": comp, "kind": val_kind, "value": x,
                             "ours_n_viol": ours["n_viol_dsafe"], "ours_lost_m": ours["lost_mean_m"],
                             "comp_n_viol": src[comp]["n_viol_dsafe"], "comp_lost_m": src[comp]["lost_mean_m"],
                             "y_data": round(y, 3), "source": f"{a.analysis}::{path}.{{{OURS},{comp}}}"})

            comp_a = "gauss_uncal" if fam == "S1" else "point_dsafe"
            if comp_a in src:
                col, mk = (C_GAUSS, "v") if fam == "S1" else (C_POINT, "^")
                mark(axes["a"], ours["n_viol_dsafe"] / src[comp_a]["n_viol_dsafe"], col, mk, "a", comp_a, "ratio")
            if "cp_mondrian_fixed" in src:
                f = src["cp_mondrian_fixed"]["lost_mean_m"]
                mark(axes["b"], (ours["lost_mean_m"] - f) / f * 100.0, C_FIXED, "D", "b", "cp_mondrian_fixed", "rel_diff_pct")
            mark(axes["c"], ours["lost_mean_m"] - src["cp_global_adaptive"]["lost_mean_m"], C_GLOBAL, "s", "c",
                 "cp_global_adaptive", "diff_m")

    for k, ax in axes.items():
        lo, hi = spec[k][2]
        vals = [r["value"] for r in rows if r["panel"] == k]
        if min(vals) < lo or max(vals) > hi:
            raise SystemExit(f"panel {k} value outside axis: {min(vals)}, {max(vals)}")
    ys5 = [y for (_, _, fam), y in zip(RUNS, ys) if fam == "S5"]
    for k in ("a", "b"):
        axes[k].text(0.5, sum(ys5) / len(ys5), "comparator not run", transform=axes[k].get_yaxis_transform(),
                     ha="center", va="center", fontsize=7.5, color="0.45")
    ycue = (ys[0] + ys[1]) / 2
    for k, left in {"a": "ours fewer", "b": "ours less", "c": "ours less"}.items():
        ref, (lo, hi) = spec[k][3], spec[k][2]
        axes[k].text(ref - 0.03 * (hi - lo), ycue, f"← {left}", ha="right", va="center", fontsize=7.5, color="0.3")
        axes[k].text(ref + 0.03 * (hi - lo), ycue, "more →", ha="left", va="center", fontsize=7.5, color="0.3")

    h = [Line2D([], [], color=C_POINT, marker="^", ls="", ms=4.6, label=r"vs point + $d_{\mathrm{safe}}$"),
         Line2D([], [], color=C_GAUSS, marker="v", ls="", ms=4.6, label="vs uncalibrated Gaussian (S1)"),
         Line2D([], [], color=C_FIXED, marker="D", ls="", ms=4.0, label="vs fixed shape"),
         Line2D([], [], color=C_GLOBAL, marker="s", ls="", ms=4.6, label="vs global CP"),
         Line2D([], [], color="black", marker="o", ls="", ms=4.6, label="test"),
         Line2D([], [], color="black", marker="o", ls="", ms=4.6, mfc="white", mew=0.9, label="cross-season")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.01, 0.998), ncol=6, frameon=False, fontsize=8,
               handletextpad=0.25, columnspacing=0.9)

    stem = "fig7_robustness"
    fig.savefig(out / f"{stem}.svg")
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png", dpi=DPI)
    plt.close(fig)

    with open(out / "fig7_values.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

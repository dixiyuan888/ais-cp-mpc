"""Fig. S3: prediction-horizon sensitivity."""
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
HORIZONS = (("10", 5), ("20", 10), ("30", 15))
REGION = (("mondrian_tube_adaptive", "Ours", "#0072B2", "o"),
          ("global_tube_adaptive", "Global CP", "#E69F00", "s"),
          ("mondrian_tube_aniso_fixed", "Fixed shape", "#009E73", "D"))
PLANNER = (("cp_mondrian_adaptive", "Ours", "#0072B2", "o"),
           ("point_dsafe", r"Point + $d_{\mathrm{safe}}$", "#404040", "^"))
NOMINAL = {5: 0.95, 10: 0.50, 15: 0.50}
STEP = 0.115



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", default="runs/horizon/horizon.json")
    ap.add_argument("--style", default=str(Path(__file__).resolve().parent / "paper.mplstyle"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plt.style.use(a.style)
    plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = json.load(open(a.horizon))["results"]

    fig = plt.figure(figsize=(190 * MM, 80 * MM), dpi=DPI)
    axes = {"a": fig.add_axes([0.075, 0.16, 0.255, 0.60]), "b": fig.add_axes([0.405, 0.16, 0.255, 0.60]),
            "c": fig.add_axes([0.735, 0.16, 0.255, 0.60])}
    spec = {"a": ("Region joint coverage", "Joint coverage", (0.40, 1.00), [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
            "b": ("Mean region area", "Mean area (km$^2$)", (0.0, 2.0), [0, 0.5, 1.0, 1.5, 2.0]),
            "c": (r"Encounters entering $d_{\mathrm{safe}}$", r"Entered $d_{\mathrm{safe}}$ (‰)", (0, 80), [0, 20, 40, 60, 80])}
    rows = []
    for k, ax in axes.items():
        title, ylab, ylim, yt = spec[k]
        ax.set_ylim(*ylim)
        ax.set_yticks(yt)
        ax.set_xlim(-0.55, 2.55)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([str(m) for _, m in HORIZONS])
        ax.set_xlabel("Planning horizon (min)")
        ax.set_ylabel(ylab)
        ax.set_title(title, pad=4)
        fig.text(ax.get_position().x0 - 0.065, ax.get_position().y1 + 0.03, f"({k})", fontweight="bold",
                 va="bottom", ha="left")
    for i, (_, mins) in enumerate(HORIZONS):
        axes["a"].plot([i - 0.42, i + 0.42], [NOMINAL[mins]] * 2, color="black", ls="--", lw=0.8, zorder=1)

    for i, (hk, mins) in enumerate(HORIZONS):
        for k, methods in (("a", REGION), ("b", REGION), ("c", PLANNER)):
            slots = [(m, s) for m in methods for s in SPLITS]
            for j, ((m, _, col, mk), s) in enumerate(slots):
                x = i + (j - (len(slots) - 1) / 2) * STEP
                if k == "c":
                    v = R[hk][s]["planner"][m]["__main__"]
                    val, n, extra = v["viol_dsafe_rate"] * 1000, v["n"], v["n_viol_dsafe"]
                    src = f"results.{hk}.{s}.planner.{m}.__main__.viol_dsafe_rate"
                    assert abs(extra / n * 1000 - val) < 1e-9
                else:
                    v = R[hk][s]["region_level"][m]["__all__"]
                    n, extra = v["n"], ""
                    if k == "a":
                        val, src = v["joint_cov"], f"results.{hk}.{s}.region_level.{m}.__all__.joint_cov"
                    else:
                        val, src = v["mean_area_m2"] / 1e6, f"results.{hk}.{s}.region_level.{m}.__all__.mean_area_m2"
                lo, hi = spec[k][2]
                if not lo <= val <= hi:
                    raise SystemExit(f"value outside axis: {k} {hk} {s} {m} {val}")
                axes[k].plot([x], [val], ls="", marker=mk, ms=4.4 if mk != "D" else 3.8, mew=0.9, mec=col,
                             mfc=col if s == "test" else "white", zorder=3)
                rows.append({"panel": k, "horizon_min": mins, "split": s, "method": m, "value": val, "n": n,
                             "n_viol_dsafe": extra, "x_data": round(x, 4), "source": f"{a.horizon}::{src}"})
    axes["c"].text(0.03, 0.97, "600 encounters per dataset\n(150 per group)", transform=axes["c"].transAxes,
                   ha="left", va="top", fontsize=7.5, color="0.3", linespacing=1.1)

    h = [Line2D([], [], color=c, marker=mk, ls="", ms=4.4 if mk != "D" else 3.8, label=lab)
         for _, lab, c, mk in REGION + PLANNER[1:]]
    h += [Line2D([], [], marker="o", ls="", ms=4.4, color="black", label="test (Jul 2025)"),
          Line2D([], [], marker="o", ls="", ms=4.4, mfc="white", mew=0.9, color="black", label="cross-season (Jan 2026)"),
          Line2D([], [], color="black", ls="--", lw=0.8, label="nominal level of the last segment")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.01, 0.998), ncol=7, frameon=False, fontsize=8,
               handletextpad=0.25, columnspacing=0.9, handlelength=1.6)

    stem = "figS3_horizon"
    fig.savefig(out / f"{stem}.svg")
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png", dpi=DPI)
    plt.close(fig)

    with open(out / "figS3_values.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

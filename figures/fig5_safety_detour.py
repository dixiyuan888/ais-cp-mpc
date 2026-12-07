"""Fig. 5: safety and detour of the closed-loop planners."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

MM = 1 / 25.4
DPI = 300
SPLITS = ("test", "xseason")
SPLIT_NAME = {"test": "test (Jul 2025)", "xseason": "cross-season (Jan 2026)"}
STYLE = {
    "ours": ("#0072B2", "o"), "global": ("#E69F00", "s"), "fixed": ("#009E73", "D"),
    "point": ("#404040", "^"), "goodwin": ("#8C8C8C", "p"), "union": ("#666666", "X"), "iso": ("#999999", "h"),
    "oracle": ("#000000", "*")}
LINES = {"ours": [("tradeoff", "ours_alpha0.10", "α = 0.10"), ("tradeoff", "ours_alpha0.05", "0.05"),
                  ("tradeoff", "ours_alpha0.01", "0.01")],
         "goodwin": [("tradeoff", "point_goodwin_domain_x0.5", "×0.5"), ("tradeoff", "point_goodwin_domain", "×1"),
                     ("tradeoff", "point_goodwin_domain_x1.5", "×1.5")]}
POINTS = {"global": ("secondary", "cp_global_adaptive"), "fixed": ("secondary", "cp_mondrian_fixed"),
          "union": ("secondary", "cp_mondrian_unionbound"), "iso": ("secondary", "cp_mondrian_iso"),
          "point": ("tradeoff", "point_dsafe"), "oracle": ("tradeoff", "oracle_point_dsafe")}
PT_LABEL = {"ours": [("0.10", (-6, 0), "right"), (None, None, None), ("0.01", (0, 10), "center")],
            "goodwin": [("\u00d70.5", (-7, 0), "right"), ("\u00d71", (0, -10), "center"), ("\u00d71.5", (0, -10), "center")]}
LEGEND = [("ours", "Ours, \u03b1 = 0.10 / 0.05 / 0.01", True), ("global", "Global CP", False),
          ("fixed", "Fixed shape", False), ("iso", "Isotropic tube", False),
          ("union", "Union-bound tube", False), ("goodwin", "Goodwin domain \u00d70.5 / \u00d71 / \u00d71.5", True),
          ("point", r"Point + $d_{\mathrm{safe}}$", False), ("oracle", "Perfect prediction", False)]
COMPARATORS = [("point_dsafe", r"Point + $d_{\mathrm{safe}}$†"), ("cp_global_adaptive", "Global CP"),
               ("cp_mondrian_fixed", "Fixed shape"), ("cp_mondrian_iso", "Isotropic tube"),
               ("cp_mondrian_unionbound", "Union-bound tube")]
C_FAV, C_EQ, C_AGAINST = "#0072B2", "#E3E3E3", "#9E9E9E"



def pmille(v, n):
    return v["n_viol_dsafe"] / n * 1000.0


def fmt_p(p):
    if p == 0.0:
        return r"$<10^{-300}$"
    m, e = f"{p:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def tradeoff_panel(ax, J, B, s, letter, rows, src_a, src_b, ylabel):
    P = J[s]["planning"]
    n = P["n_main"]

    def val(kind, key):
        v = J[s]["tradeoff"][key] if kind == "tradeoff" else P["secondary"][key]
        path = f"{s}.tradeoff.{key}" if kind == "tradeoff" else f"{s}.planning.secondary.{key}"
        return v["lost_mean_m"], pmille(v, n), v["n_viol_dsafe"], path

    filled = s == "test"
    ymax = 40
    ax.set_xscale("log")
    ax.set_xlim(30, 1100)
    ax.set_ylim(0, ymax)
    xy_of = {}
    for name, pts in LINES.items():
        col, mk = STYLE[name]
        xy = [val(k, key) for k, key, _ in pts]
        ax.plot([p[0] for p in xy], [p[1] for p in xy], color=col, lw=1.0, ls="-" if filled else "--", zorder=2)
        for (x, y, cnt, path), (_, key, _), (lab, off, ha) in zip(xy, pts, PT_LABEL[name]):
            ax.plot([x], [y], ls="", marker=mk, ms=5.5 if mk == "p" else 5, mew=0.9, mec=col,
                    mfc=col if filled else "white", zorder=3)
            if lab:
                ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=7.5)
            xy_of[key] = (x, y)
            rows.append({"panel": letter, "split": s, "series": name, "item": key, "x_lost_mean_m": x,
                         "y_per_mille": y, "n_viol_dsafe": cnt, "n_main": n, "source": f"{src_a}::{path}"})
    for name, (kind, key) in POINTS.items():
        col, mk = STYLE[name]
        x, y, cnt, path = val(kind, key)
        ax.plot([x], [y], ls="", marker=mk, ms=8 if mk == "*" else 5, mew=0.9, mec=col,
                mfc=col if filled else "white", zorder=4 if name == "global" else 3)
        xy_of[key] = (x, y)
        rows.append({"panel": letter, "split": s, "series": name, "item": key, "x_lost_mean_m": x, "y_per_mille": y,
                     "n_viol_dsafe": cnt, "n_main": n, "source": f"{src_a}::{path}"})
    xg, yg = xy_of["cp_global_adaptive"]
    xo, yo = xy_of["ours_alpha0.05"]
    ax.annotate(f"Global CP \u2248 ours (\u03b1 = 0.05)\n\u0394 mean {xo - xg:+.1f} m".replace("-", "\u2212"),
                xy=(xg, min(yg, yo) - 0.6), xytext=(xg, 5.0), ha="center", va="center", fontsize=7.5,
                arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3", shrinkA=1, shrinkB=0))
    na = B["results"][s]["summary"]["no_action_reference"]["__main__"]
    if na["n"] != n:
        raise SystemExit("no-action reference and analysis disagree on the main-stratum size")
    na_pm = na["viol_dsafe_rate"] * 1000.0
    ax.annotate("", xy=(35, ymax), xytext=(35, ymax - 3.2),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black", mutation_scale=8, shrinkA=0, shrinkB=0))
    ax.text(38, ymax - 1.6, f"No action: {na_pm:.0f}\u2030 (off scale)", ha="left", va="center", fontsize=8)
    rows.append({"panel": letter, "split": s, "series": "no_action", "item": "no_action_reference", "x_lost_mean_m": "",
                 "y_per_mille": na_pm, "n_viol_dsafe": round(na["viol_dsafe_rate"] * na["n"]), "n_main": na["n"],
                 "source": f"{src_b}::results.{s}.summary.no_action_reference.__main__.viol_dsafe_rate"})
    ax.xaxis.set_major_locator(FixedLocator([30, 100, 300, 1000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Mean lost progress per encounter (m)")
    if ylabel:
        ax.set_ylabel("Encounters entering $d_{\\mathrm{safe}}$ (\u2030)")
    ax.set_title(SPLIT_NAME[s], fontsize=10, pad=4)
    ax.text(-0.17 if ylabel else -0.12, 1.06, f"({letter})", transform=ax.transAxes, fontweight="bold",
            va="bottom", ha="left")


def method_legend(fig):
    h = []
    for name, label, line in LEGEND:
        col, mk = STYLE[name]
        h.append(Line2D([], [], color=col, marker=mk, ms=8 if mk == "*" else 5, mew=0.9, lw=1.0 if line else 0,
                        ls="-" if line else "", label=label))
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.53, 0.997), ncol=4, frameon=False, fontsize=8.5,
               handletextpad=0.4, columnspacing=1.4, handlelength=2.0)


def paired_panel(ax, J, rows, src_a, fig):
    yc = {key: i for i, (key, _) in enumerate(COMPARATORS)}
    h = 0.34
    ax.set_xlim(0, 100)
    ax.set_ylim(len(COMPARATORS) - 0.45, -0.55)
    tx = {"mean": 1.10, "median": 1.27, "p": 1.46}
    for key, label in COMPARATORS:
        for k, s in enumerate(SPLITS):
            c = next(c for c in J[s]["planning"]["confirmatory"] if c["other"] == key)
            y = yc[key] + (k - 0.5) * (h + 0.04)
            if c["kind"] == "viol":
                d = c["ours_only"] + c["other_only"]
                fav, eq, ag = 100 * c["other_only"] / d, 0.0, 100 * c["ours_only"] / d
                mean_t, med_t = f"{c['ours_only']} vs {c['other_only']}", "–"
            else:
                fav, ag = 100 * c["frac_ours_lower"], 100 * c["frac_ours_higher"]
                eq = 100 - fav - ag
                mean_t, med_t = (f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}" for v in (c["mean_diff"], c["median_diff"]))
                mean_t, med_t = (t.replace("-", "−") for t in (mean_t, med_t))
                if med_t in ("0.0", "−0.0"):
                    med_t = "0"
            left = 0.0
            for w, col, tcol in ((fav, C_FAV, "white"), (eq, C_EQ, "black"), (ag, C_AGAINST, "black")):
                if w > 0:
                    ax.barh(y, w, left=left, height=h, color=col, edgecolor="white", linewidth=0.4, zorder=2)
                    if w >= 9:
                        ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=7, color=tcol, zorder=3)
                left += w
            ax.text(-1.2, y, {"xseason": "cross-season"}.get(s, s), ha="right", va="center", fontsize=7.5)
            for col_key, t in (("mean", mean_t), ("median", med_t), ("p", fmt_p(c["p_holm"]))):
                ax.text(tx[col_key], y, t, transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=7.5)
            rows.append({"panel": "c", "split": s, "series": key, "item": c["kind"], "favours_ours_pct": fav,
                         "equal_pct": eq, "favours_comparator_pct": ag, "mean_t": mean_t, "median_t": med_t,
                         "p_holm": c["p_holm"], "source": f"{src_a}::{s}.planning.confirmatory[other={key}]"})
    for col_key, head in (("mean", "Δ mean\n(m)"), ("median", "Δ median\n(m)"), ("p", "p\n(Holm)")):
        ax.text(tx[col_key], -0.62, head, transform=ax.get_yaxis_transform(), ha="center", va="bottom", fontsize=8,
                linespacing=1.1)
    ax.set_yticks(range(len(COMPARATORS)))
    ax.set_yticklabels([lab for _, lab in COMPARATORS])
    ax.tick_params(axis="y", length=0, pad=46)
    ax.set_xlabel("Share of encounters (%)")
    ax.text(-0.53, 1.02, "(c)", transform=ax.transAxes, fontweight="bold", va="bottom", ha="left")
    handles = [Patch(color=C_FAV, label="favours ours"), Patch(color=C_EQ, label="equal"),
               Patch(color=C_AGAINST, label="favours comparator")]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=8,
              handlelength=1.2, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="runs/analysis/analysis.json")
    ap.add_argument("--batch", default="runs/batch/batch.json")
    ap.add_argument("--style", default=str(Path(__file__).resolve().parent / "paper.mplstyle"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plt.style.use(a.style)
    plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
    plt.rcParams["mathtext.fontset"] = "stix"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    J = json.load(open(a.analysis))
    B = json.load(open(a.batch))

    fig = plt.figure(figsize=(190 * MM, 155 * MM), dpi=DPI)
    ax_a = fig.add_axes([0.085, 0.555, 0.40, 0.335])
    ax_b = fig.add_axes([0.575, 0.555, 0.40, 0.335])
    ax_c = fig.add_axes([0.255, 0.13, 0.42, 0.295])
    rows_ab, rows_c = [], []
    tradeoff_panel(ax_a, J, B, "test", "a", rows_ab, a.analysis, a.batch, True)
    tradeoff_panel(ax_b, J, B, "xseason", "b", rows_ab, a.analysis, a.batch, False)
    paired_panel(ax_c, J, rows_c, a.analysis, fig)
    method_legend(fig)
    fig.text(0.02, 0.006, "Filled markers and solid lines: test; open markers and dashed lines: cross-season.\n"
             "† $d_{\\mathrm{safe}}$ entry, counted over the encounters in which only one of the two planners entered $d_{\\mathrm{safe}}$ "
             "(ours only vs point only); all other rows: lost progress per encounter.",
             fontsize=7.5, ha="left", va="bottom", linespacing=1.2)

    stem = "fig5_safety_detour"
    fig.savefig(out / f"{stem}.svg")
    fig.savefig(out / f"{stem}.pdf")
    fig.savefig(out / f"{stem}.png", dpi=DPI)
    plt.close(fig)

    for name, rr in (("fig5_values_tradeoff.csv", rows_ab), ("fig5_values_paired.csv", rows_c)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0].keys()))
            w.writeheader()
            w.writerows(rr)


if __name__ == "__main__":
    main()

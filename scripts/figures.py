"""Figures for the paper/slides from a suite folder (report.parquet, guard_comparisons).

    python scripts/figures.py .tmp/suite            # writes .tmp/suite/figures/*.pdf and *.png

fig1_optimizers   each optimizer vs the default plan, per split family (95% intervals)
fig2_limiters     each limiter's effect vs its bare optimizer: boost difference,
                  dot = 95% interval excludes zero
fig3_tradeoff     regression removed and benefit kept, per limiter and optimizer
                  (mean over split families)

Colours: categorical blue for marks, diverging blue (better) / red (worse) with
a grey midpoint for the heatmap; text stays in neutral inks.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2
DIVERGING = LinearSegmentedColormap.from_list(
    "better_worse", ["#a51d1e", "#ec8c8c", "#efefef", "#84b9f3", "#0f4a96"]
)

OPTIMIZERS = ["best_global", "gbdt", "bao5", "bao26", "hero"]
NAMES = {
    "best_global": "Best single hint set", "gbdt": "GBDT", "bao5": "Bao (5 arms)",
    "bao26": "Bao (26 arms)", "hero": "HERO", "fastgres": "FASTgres",
}
GUARDS = ["gbdt_guard", "unseen_guard", "eraser", "eraser_s1"]
GUARD_NAMES = {
    "gbdt_guard": "GBDT guard", "unseen_guard": "Unseen-feature guard",
    "eraser": "Eraser (stage 2)", "eraser_s1": "Eraser (stage 1 + 2)",
}
FAMILY_NAMES = {
    ("job_lehmann", "leave_one_out"): "JOB · Lehmann leave-one-out",
    ("job_lehmann", "random"): "JOB · Lehmann random",
    ("job_lehmann", "base_query"): "JOB · Lehmann base query",
    ("job_hero_random", "hero_random"): "JOB · HERO random",
    ("job_hero_structure", "hero_structure"): "JOB · HERO structure",
    ("job_structure_disjoint", "structure_disjoint"): "JOB · structure-disjoint",
    ("job_hero_fast_slow", "hero_fast_to_slow"): "JOB · fast → slow",
    ("job_hero_fast_slow", "hero_slow_to_fast"): "JOB · slow → fast",
    ("job_to_sq", "job_to_sq"): "JOB → SQ",
    ("sq_hero_random", "hero_random"): "SQ · HERO random",
    ("sq_hero_fast_slow", "hero_fast_to_slow"): "SQ · fast → slow",
    ("sq_hero_fast_slow", "hero_slow_to_fast"): "SQ · slow → fast",
    ("tpch_random", "tpch_random"): "TPC-H · random",
}


def _style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _families(report):
    keys = [k for k in FAMILY_NAMES if ((report["item"] == k[0]) & (report["family"] == k[1])).any()]
    return keys, [FAMILY_NAMES[k] for k in keys]


def _save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / name}.pdf/.png")


def fig_optimizers(report, out, clip=(-100, 100)):
    keys, labels = _families(report)
    optimizers = [o for o in OPTIMIZERS if o in set(report["policy"])]
    fig, axes = plt.subplots(1, len(optimizers), figsize=(2.3 * len(optimizers), 0.32 * len(keys) + 1.2),
                             sharey=True)
    y = np.arange(len(keys))[::-1]
    lo, hi = clip
    for ax, opt in zip(axes, optimizers):
        rows = report.set_index(["item", "family", "policy"])
        for yi, key in zip(y, keys):
            if (key[0], key[1], opt) not in rows.index:
                ax.text(4, yi, "not supported", ha="left", va="center", fontsize=7, color=INK_2)
                continue
            r = rows.loc[(key[0], key[1], opt)]
            est, l, h = 100 * r["vs_default"], 100 * r["vs_default_low"], 100 * r["vs_default_high"]
            ax.plot([max(l, lo), min(h, hi)], [yi, yi], color=INK_2, linewidth=1.2, solid_capstyle="round")
            if lo <= est <= hi:
                ax.plot(est, yi, "o", markersize=5.5, color=BLUE, markeredgecolor="white", markeredgewidth=1.2)
            else:  # clipped estimate: arrow at the edge, value printed above the line
                edge = lo if est < lo else hi
                ax.plot(edge, yi, "<" if est < lo else ">", markersize=6, color=BLUE, clip_on=False)
                ax.annotate(f"{est:+.0f}%", (edge, yi), fontsize=7, color=INK,
                            ha="left" if est < lo else "right", va="bottom",
                            xytext=(4 if est < lo else -4, 4), textcoords="offset points")
        ax.axvline(0, color=INK_2, linewidth=0.8)
        ax.set_xlim(lo, hi)
        ax.set_title(NAMES.get(opt, opt), fontsize=9, color=INK)
        ax.set_xlabel("E2E boost vs default, %", fontsize=8, color=INK_2)
        _style(ax)
    axes[0].set_yticks(y, labels, fontsize=8, color=INK)
    fig.suptitle("Learned optimizers against the default plan (95% bootstrap intervals; axis clipped at ±100%)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    _save(fig, out, "fig1_optimizers")


def fig_limiters(report, out, limit=40):
    keys, labels = _families(report)
    optimizers = [o for o in OPTIMIZERS if o != "best_global" and o in set(report["policy"])]
    columns = [(o, g) for o in optimizers for g in GUARDS]
    data = np.full((len(keys), len(columns)), np.nan)
    sig = np.zeros_like(data, dtype=bool)
    rows = report.set_index(["item", "family", "policy"])
    for i, key in enumerate(keys):
        for j, (o, g) in enumerate(columns):
            idx = (key[0], key[1], f"{o}+{g}")
            if idx in rows.index:
                r = rows.loc[idx]
                data[i, j] = 100 * r["vs_bare"]
                sig[i, j] = r["vs_bare_low"] > 0 or r["vs_bare_high"] < 0

    keep = ~np.isnan(data).all(axis=0)  # e.g. Eraser cannot wrap HERO
    columns = [c for c, k in zip(columns, keep) if k]
    data, sig = data[:, keep], sig[:, keep]
    starts = [j for j, (o, _) in enumerate(columns) if j == 0 or columns[j - 1][0] != o]

    fig, ax = plt.subplots(figsize=(0.42 * len(columns) + 3.2, 0.34 * len(keys) + 1.9))
    image = ax.imshow(np.clip(data, -limit, limit), cmap=DIVERGING,
                      norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto")
    for i in range(len(keys)):
        for j in range(len(columns)):
            if np.isnan(data[i, j]):
                ax.text(j, i, "–", ha="center", va="center", fontsize=7, color=INK_2)
            elif sig[i, j]:
                dark = abs(data[i, j]) > 0.6 * limit
                ax.plot(j, i, "o", markersize=3.4, color="white" if dark else INK)
    for start in starts[1:]:
        ax.axvline(start - 0.5, color="white", linewidth=3)
    ax.set_yticks(range(len(keys)), labels, fontsize=8, color=INK)
    ax.set_xticks(range(len(columns)), [GUARD_NAMES[g] for _, g in columns], rotation=60, ha="right",
                  fontsize=7, color=INK)
    for k, start in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(columns)
        ax.text((start + end - 1) / 2, -0.9, NAMES[columns[start][0]], ha="center", va="bottom",
                fontsize=9, color=INK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.6, pad=0.02)
    bar.set_label(f"Boost vs bare optimizer, % (clipped at ±{limit})", fontsize=8, color=INK_2)
    bar.ax.tick_params(labelsize=7, colors=INK_2)
    ax.set_title("Limiters composed with each optimizer (veto → default plan). Dot: 95% interval "
                 "excludes 0; –: not supported\n(Eraser needs a latency score for every plan, so it "
                 "cannot wrap HERO; no SQL text for TPC-H)",
                 fontsize=9, color=INK, loc="left", pad=26)
    _save(fig, out, "fig2_limiters")


def fig_tradeoff(comparisons, out):
    strict = comparisons.loc[~comparisons["policy"].str.contains(r"\[next\]")].copy()
    strict["guard"] = strict["policy"].str.split("+").str[1]
    strict = strict.loc[strict["guard"].isin(GUARDS)]
    per_family = strict.groupby(["guard", "selector", "item", "split_type"])[
        ["removed_regression", "kept_benefit"]].mean()
    means = per_family.groupby(["guard", "selector"]).mean().reset_index()

    selectors = [o for o in OPTIMIZERS if o in set(means["selector"])]
    fig, axes = plt.subplots(1, len(GUARDS), figsize=(2.5 * len(GUARDS), 0.42 * len(selectors) + 1.5),
                             sharex=True, sharey=True)
    y = np.arange(len(selectors))[::-1]
    for ax, guard in zip(axes, GUARDS):
        sub = means.loc[means["guard"] == guard].set_index("selector")
        for yi, sel in zip(y, selectors):
            if sel not in sub.index:
                ax.text(0.02, yi, "not supported", fontsize=7, color=INK_2, va="center")
                continue
            removed, kept = sub.loc[sel, "removed_regression"], sub.loc[sel, "kept_benefit"]
            # Removed above, kept below the row line, so equal values never hide each other.
            ax.plot(removed, yi + 0.14, "o", markersize=7, color=BLUE, markeredgecolor="white",
                    markeredgewidth=1.5, zorder=3, label="Regression removed" if yi == y[0] else None)
            ax.plot(kept, yi - 0.14, "o", markersize=7, color=ORANGE, markeredgecolor="white",
                    markeredgewidth=1.5, zorder=3, label="Benefit kept" if yi == y[0] else None)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.6, len(selectors) - 0.4)
        ax.set_title(GUARD_NAMES[guard], fontsize=9, color=INK)
        _style(ax)
    axes[0].set_yticks(y, [NAMES[s] for s in selectors], fontsize=8, color=INK)
    fig.supxlabel("Share of the bare optimizer's regression (removed) or benefit (kept)",
                  fontsize=8, color=INK_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("What each limiter removes and keeps (veto → default; mean over split families; "
                 "ideal: both at 1)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, out, "fig3_tradeoff")


def main(root: str) -> None:
    root = Path(root)
    report = pd.read_parquet(root / "report.parquet")
    comparisons = []
    for path in sorted(root.glob("*/seed*/guard_comparisons.parquet")):
        frame = pd.read_parquet(path)
        if not frame.empty:
            frame.insert(0, "item", path.parts[-3])
            comparisons.append(frame)
    out = root / "figures"
    out.mkdir(exist_ok=True)
    fig_optimizers(report, out)
    fig_limiters(report, out)
    fig_tradeoff(pd.concat(comparisons, ignore_index=True), out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".tmp/suite")

"""One comparison table over every suite item, split family and policy.

    python -m fcahbo.eval.report .tmp/suite [--resamples 10000]

Writes to the suite folder:
  report.md        tables per item (markdown)
  report.parquet   the same rows, unformatted
  parts.parquet    per-part rows (job_to_sq: in_distribution / ood)

Per (item, family, policy), over all splits x seeds of the family:
  boost        E2E boost, mean ± std over splits (and seeds)
  vs default   paired bootstrap of the boost: estimate [95% interval]
  vs bare      guarded policies: boost(guarded) - boost(bare), same seed
  of optimum   boost of optimum, mean ± std
  GM speedup   geometric-mean speedup, mean
  degraded     test queries with cost >= 1.2x default: count / total (%),
               counts summed over splits and averaged over seeds
  timeouts, censored   counts, same convention
  removed R, kept B    Eraser's removed regression / kept benefit, means
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fcahbo.eval.stats import paired_bootstrap


REFERENCES = ("default", "oracle", "best_global")
DEGRADED = 1.2


def load(root: Path) -> dict[str, pd.DataFrame]:
    tables = {"summary": [], "query_decisions": [], "guard_comparisons": [], "skipped": []}
    for item_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for seed_dir in sorted(item_dir.glob("seed*")):
            for name in tables:
                path = seed_dir / f"{name}.parquet"
                if path.exists():
                    frame = pd.read_parquet(path)
                    if not frame.empty:
                        frame.insert(0, "item", item_dir.name)
                        tables[name].append(frame)
    if not tables["summary"]:
        raise FileNotFoundError(f"No suite results under {root}")
    return {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for k, v in tables.items()}


def policy_order(policy: str) -> tuple:
    if policy in REFERENCES:
        return (0, REFERENCES.index(policy), "")
    selector, _, guard = policy.partition("+")
    return (1, selector, (1 if "[next]" in guard else 0, guard))


def _strata(decisions: pd.DataFrame, policy: str, reference: str | None):
    """Per (split, seed): (cost policy, cost reference, cost default) aligned by query."""
    mine = decisions.loc[decisions["policy"] == policy]
    strata = []
    for (split, seed), group in mine.groupby(["split", "seed"]):
        group = group.sort_values("query")
        default = group["default_ms"].to_numpy()
        if reference is None:
            other = default
        else:
            ref = decisions.loc[
                (decisions["policy"] == reference)
                & (decisions["split"] == split)
                & (decisions["seed"] == seed)
            ].sort_values("query")
            if list(ref["query"]) != list(group["query"]):
                raise ValueError(f"{policy} vs {reference}: different queries in {split}")
            other = ref["exec_ms"].to_numpy()
        strata.append((group["exec_ms"].to_numpy(), other, default))
    return strata


def _counts(decisions: pd.DataFrame) -> dict:
    """Counts summed over splits, averaged over seeds."""
    per_seed = decisions.groupby("seed").agg(
        queries=("query", "size"),
        degraded=("rel_latency", lambda r: int((r >= DEGRADED).sum())),
        timeouts=("timed_out", "sum"),
        censored=("label", lambda l: int((l == "censored").sum())),
    )
    return per_seed.mean().to_dict()


def _pm(series: pd.Series, scale: float = 100.0, digits: int = 1) -> str:
    values = series.dropna() * scale
    if values.empty:
        return ""
    if len(values) == 1:
        return f"{values.iloc[0]:+.{digits}f}"
    return f"{values.mean():+.{digits}f} ± {values.std(ddof=1):.{digits}f}"


def build(root: Path, resamples: int = 10_000) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = load(root)
    summary, decisions = tables["summary"], tables["query_decisions"]
    comparisons = tables["guard_comparisons"]

    rows, part_rows = [], []
    for (item, family), fam in summary.groupby(["item", "split_type"], sort=False):
        fam_decisions = decisions.loc[(decisions["item"] == item) & (decisions["split_type"] == family)]

        for policy in sorted(fam["policy"].unique(), key=policy_order):
            runs = fam.loc[fam["policy"] == policy]
            pol_decisions = fam_decisions.loc[fam_decisions["policy"] == policy]
            selector = policy.partition("+")[0] if "+" in policy else None

            vs_default = paired_bootstrap(
                _strata(fam_decisions, policy, None), resamples=resamples
            )
            vs_bare = (
                paired_bootstrap(_strata(fam_decisions, policy, selector), resamples=resamples)
                if selector
                else None
            )
            comp = comparisons.loc[
                (comparisons["item"] == item)
                & (comparisons["split_type"] == family)
                & (comparisons["policy"] == policy)
            ] if not comparisons.empty else pd.DataFrame()
            counts = _counts(pol_decisions)

            rows.append({
                "item": item,
                "family": family,
                "policy": policy,
                "splits": runs["split"].nunique(),
                "seeds": runs["seed"].nunique(),
                "test_queries": counts["queries"],
                "boost_mean": runs["e2e_boost"].mean(),
                "boost_std": runs["e2e_boost"].std(ddof=1),
                "boost_text": _pm(runs["e2e_boost"]),
                "vs_default": vs_default.estimate,
                "vs_default_low": vs_default.low,
                "vs_default_high": vs_default.high,
                "vs_default_text": vs_default.text(),
                "vs_bare": None if vs_bare is None else vs_bare.estimate,
                "vs_bare_low": None if vs_bare is None else vs_bare.low,
                "vs_bare_high": None if vs_bare is None else vs_bare.high,
                "vs_bare_text": "" if vs_bare is None else vs_bare.text(),
                "of_optimum_text": _pm(runs["boost_of_optimum"]),
                "gm_speedup": runs["gm_speedup"].mean(),
                "degraded": counts["degraded"],
                "timeouts": counts["timeouts"],
                "censored": counts["censored"],
                "removed_regression": comp["removed_regression"].mean() if not comp.empty else np.nan,
                "kept_benefit": comp["kept_benefit"].mean() if not comp.empty else np.nan,
            })

            if pol_decisions["part"].notna().any():
                for part, sub in pol_decisions.groupby("part"):
                    part_counts = _counts(sub)
                    boost = paired_bootstrap(_strata(sub, policy, None), resamples=resamples)
                    part_rows.append({
                        "item": item, "family": family, "policy": policy, "part": part,
                        "test_queries": part_counts["queries"],
                        "boost": boost.estimate, "boost_text": boost.text(),
                        "degraded": part_counts["degraded"],
                    })

    return pd.DataFrame(rows), pd.DataFrame(part_rows)


def _count(value, total) -> str:
    value = float(value)
    text = f"{value:.0f}" if value == int(value) else f"{value:.1f}"
    return f"{text}/{total:.0f} ({100 * value / total:.0f}%)"


def markdown(report: pd.DataFrame, parts: pd.DataFrame, config: dict | None) -> str:
    lines = ["# Comparison report", ""]
    if config:
        lines += [
            f"Settings: dops {config.get('dops')}, regression threshold "
            f"{config.get('threshold')}x, planning time "
            f"{'included' if config.get('include_planning') else 'excluded'}, seeds {config.get('seeds')}.",
            "",
        ]
    lines += [
        "Boost: E2E boost % (mean ± std over splits/seeds). Intervals: paired "
        "bootstrap over test queries, 95%. Degraded: queries ≥ 1.2x default.",
        "",
    ]
    for (item, family), group in report.groupby(["item", "family"], sort=False):
        first = group.iloc[0]
        lines += [
            f"## {item} · {family} ({first['splits']} split{'s' if first['splits'] > 1 else ''}, "
            f"{first['test_queries']:.0f} test queries)",
            "",
            "| Policy | Boost % | vs default % [95%] | vs bare % [95%] | Of optimum % | GM | Degraded | Timeouts | Removed R | Kept B |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for _, r in group.iterrows():
            removed = "" if pd.isna(r["removed_regression"]) else f"{r['removed_regression']:.2f}"
            kept = "" if pd.isna(r["kept_benefit"]) else f"{r['kept_benefit']:.2f}"
            lines.append(
                f"| {r['policy']} | {r['boost_text']} | {r['vs_default_text']} | {r['vs_bare_text']} | "
                f"{r['of_optimum_text']} | {r['gm_speedup']:.3f} | {_count(r['degraded'], r['test_queries'])} | "
                f"{r['timeouts']:.0f} | {removed} | {kept} |"
            )
        lines.append("")

    if not parts.empty:
        lines += ["## Per part (in_distribution / ood)", "",
                  "| Item | Policy | Part | Queries | Boost % [95%] | Degraded |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for _, r in parts.iterrows():
            lines.append(
                f"| {r['item']} | {r['policy']} | {r['part']} | {r['test_queries']:.0f} | "
                f"{r['boost_text']} | {_count(r['degraded'], r['test_queries'])} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> pd.DataFrame:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--resamples", type=int, default=10_000)
    args = parser.parse_args(argv)

    report, parts = build(args.root, args.resamples)
    config_path = args.root / "suite.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else None

    report.to_parquet(args.root / "report.parquet", index=False)
    parts.to_parquet(args.root / "parts.parquet", index=False)
    (args.root / "report.md").write_text(markdown(report, parts, config))
    print(f"Wrote {args.root / 'report.md'} ({len(report)} rows)")
    return report


if __name__ == "__main__":
    main()

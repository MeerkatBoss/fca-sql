"""Query-level train/test splits.

A SplitSet holds named splits; each has train and test queries, a family (the
split type results are averaged over), and optionally a "part" label per test
query (e.g. in-distribution vs OOD).

| Family               | Splits                    | Source                                                |
| -------------------- | ------------------------- | ----------------------------------------------------- |
| leave_one_out        | 3 (JOB)                   | Lehmann et al., published (datasets/lehmann)          |
| random               | 3 (JOB)                   | Lehmann et al., published                             |
| base_query           | 3 (JOB)                   | Lehmann et al., published                             |
| hero_random          | 10 (JOB, SQ)              | HERO, published (datasets/hero, hero_splits.py)       |
| hero_structure       | 10 (JOB)                  | HERO, published; train and test SHARE structures      |
| hero_fast_to_slow    | 1 (JOB, SQ)               | HERO, published                                       |
| hero_slow_to_fast    | 1 (JOB, SQ)               | HERO, published                                       |
| structure_disjoint   | 5 folds (JOB)             | proposal's hard split: no shared default structure    |
| job_to_sq            | 1 (JOB+SQ)                | proposal; test parts in_distribution / ood            |
| tpch_random          | 5 seeds (TPC-H)           | HERO's random rule (50/50); no published TPC-H splits |
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import pandas as pd


SIDES = ("train", "test")


class SplitSet:
    """Named query-level splits: split, set, query[, part] rows."""

    def __init__(self, frame: pd.DataFrame, name: str = "splits") -> None:
        required = {"split", "set", "query"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Split table misses columns {sorted(missing)}")

        frame = frame.copy()
        if "family" not in frame.columns:
            frame["family"] = frame["split"].map(split_family)
        if "part" not in frame.columns:
            frame["part"] = None

        if frame.empty:
            raise ValueError(f"No splits in {name}")
        if frame.duplicated(["split", "set", "query"]).any():
            raise ValueError("Duplicate (split, set, query) rows")
        if not frame["set"].isin(SIDES).all():
            raise ValueError("set must be 'train' or 'test'")

        for split, group in frame.groupby("split"):
            train = set(group.loc[group["set"] == "train", "query"])
            test = set(group.loc[group["set"] == "test", "query"])
            if not train or not test:
                raise ValueError(f"Split {split!r} must contain train and test")
            if train & test:
                raise ValueError(f"Train/test overlap in split {split!r}")
            if group["family"].nunique() != 1:
                raise ValueError(f"Split {split!r} has several families")

        self.frame = frame.reset_index(drop=True)
        self.name = name

    @property
    def split_names(self) -> tuple[str, ...]:
        return tuple(sorted(self.frame["split"].unique(), key=_natural))

    def family(self, split: str) -> str:
        return str(self.frame.loc[self.frame["split"] == split, "family"].iloc[0])

    def queries(self, split: str, part: str) -> tuple[str, ...]:
        if part not in SIDES:
            raise ValueError("part must be 'train' or 'test'")
        selected = self.frame.loc[
            (self.frame["split"] == split) & (self.frame["set"] == part), "query"
        ]
        if selected.empty:
            raise KeyError(f"Unknown split/part: {split!r}, {part!r}")
        return tuple(sorted(selected.unique()))

    def parts(self, split: str) -> dict[str, str | None]:
        """Test query -> part label (None when the split has no parts)."""
        test = self.frame.loc[(self.frame["split"] == split) & (self.frame["set"] == "test")]
        return dict(zip(test["query"], test["part"]))

    def subset(self, split_names: Iterable[str]) -> "SplitSet":
        names = set(split_names)
        unknown = names - set(self.split_names)
        if unknown:
            raise KeyError(f"Unknown splits: {sorted(unknown)}")
        return SplitSet(self.frame.loc[self.frame["split"].isin(names)], self.name)


class LehmannSplits(SplitSet):
    """Lehmann et al. published splits (datasets/lehmann/lehmann_splits.csv)."""

    def __init__(self, root: str | Path = "datasets/lehmann", workload: str = "job") -> None:
        frame = _read(Path(root) / "lehmann_splits.csv", workload)
        super().__init__(frame, name=f"lehmann:{workload}")
        self.workload = workload


def hero_splits(
    root: str | Path = "datasets/hero",
    workload: str = "job",
    families: Iterable[str] | None = None,
) -> SplitSet:
    """HERO's published splits (datasets/hero/hero_splits.csv)."""
    frame = _read(Path(root) / "hero_splits.csv", workload)
    frame["family"] = frame["split"].map(split_family)
    if families is not None:
        frame = frame.loc[frame["family"].isin(set(families))]
    return SplitSet(frame, name=f"hero:{workload}")


def hero_rule_random_splits(
    queries: Iterable[str],
    seeds: Iterable[int],
    family: str,
    ratio: float = 0.5,
) -> SplitSet:
    """HERO's get_traintest_split([queries], ratio, seed): shuffle, first part trains.

    Queries are sorted first; HERO shuffled os.listdir order, so seeds do not
    reproduce HERO's own lists (use hero_splits for those).
    """
    rows = []
    for seed in seeds:
        group = sorted(queries)
        random.seed(seed)
        random.shuffle(group)
        pivot = int(len(group) * ratio)
        split = f"{family}_{seed}"
        rows += [(split, "train", q) for q in group[:pivot]]
        rows += [(split, "test", q) for q in group[pivot:]]
    frame = pd.DataFrame(rows, columns=["split", "set", "query"])
    frame["family"] = family
    return SplitSet(frame, name=family)


def structure_disjoint_splits(
    signatures: dict[str, tuple],
    folds: int = 5,
    seed: int = 0,
    family: str = "structure_disjoint",
) -> SplitSet:
    """k folds over default-plan structures: a structure is never on both sides.

    Structure groups are shuffled with ``seed``, then assigned largest first to
    the fold with the fewest queries (ties: lowest fold), so folds are balanced.
    """
    if folds < 2:
        raise ValueError("folds must be >= 2")

    groups: dict[tuple, list[str]] = defaultdict(list)
    for query, signature in sorted(signatures.items()):
        groups[signature].append(query)

    if len(groups) < folds:
        raise ValueError(f"Only {len(groups)} structures for {folds} folds")

    ordered = list(groups.values())
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=len, reverse=True)  # stable: shuffled order breaks ties

    assignment: list[list[str]] = [[] for _ in range(folds)]
    for group in ordered:
        target = min(range(folds), key=lambda i: (len(assignment[i]), i))
        assignment[target].extend(group)

    rows = []
    for i, test in enumerate(assignment):
        split = f"{family}_{i}"
        test_set = set(test)
        rows += [(split, "test", q) for q in sorted(test_set)]
        rows += [(split, "train", q) for q in sorted(signatures) if q not in test_set]
    frame = pd.DataFrame(rows, columns=["split", "set", "query"])
    frame["family"] = family
    return SplitSet(frame, name=family)


def cross_benchmark_split(
    train_queries: Iterable[str],
    test_queries: Iterable[str],
    signatures: dict[str, tuple],
    name: str = "job_to_sq",
) -> SplitSet:
    """Train on one benchmark, test on another; test parts by default structure.

    part = "in_distribution" if the test query's default-plan structure occurs
    among the training queries, else "ood".
    """
    train = sorted(set(train_queries))
    seen = {signatures[q] for q in train}
    rows = [(name, "train", q, None) for q in train]
    rows += [
        (name, "test", q, "in_distribution" if signatures[q] in seen else "ood")
        for q in sorted(set(test_queries))
    ]
    frame = pd.DataFrame(rows, columns=["split", "set", "query", "part"])
    frame["family"] = name
    return SplitSet(frame, name=name)


def split_family(split: str) -> str:
    """Family of a published split name: the name without a trailing _<number>."""
    head, _, tail = split.rpartition("_")
    family = head if tail.isdigit() else split
    if family.endswith("_split"):  # Lehmann: random_split_1 -> random
        family = family[: -len("_split")]
    return family


def _read(path: Path, workload: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame.loc[frame["workload"] == workload].drop(columns="workload")
    if frame.empty:
        raise ValueError(f"No splits for workload={workload!r} in {path}")
    return frame.reset_index(drop=True)


def _natural(name: str):
    head, _, tail = name.rpartition("_")
    return (head, int(tail)) if tail.isdigit() else (name, -1)

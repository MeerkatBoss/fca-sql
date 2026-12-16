import gzip
import json
import subprocess
from pathlib import Path
from typing import Any


_DEFAULT_SIGNATURE_CACHE: dict = {}
_PLAN_CATALOG_CACHE: dict = {}


def logical_plan_signature(plan: dict[str, Any]) -> tuple:
    """Operators, relation, alias and ordered tree shape."""
    return (
        plan.get("Node Type"),
        plan.get("Relation Name"),
        plan.get("Alias"),
        tuple(
            logical_plan_signature(child)
            for child in plan.get("Plans", [])
        ),
    )


def _scope(runs) -> tuple[frozenset[str], frozenset[int]]:
    """(benchmarks, dops) loaded by an hbo workload."""
    return frozenset(runs.benchmarks), frozenset(int(d) for d in runs.dops)


def _cache_key(path: Path, runs) -> tuple:
    stat = path.stat()
    benchmarks, dops = _scope(runs)
    return (
        str(path.resolve()),
        benchmarks,
        dops,
        stat.st_size,
        stat.st_mtime_ns,
    )


def load_plan_catalog(
    runs,
    root: str | Path = "datasets/hbo_bench",
) -> dict[tuple[str, str], dict]:
    """(query, plan_id) -> EXPLAIN root node, for the workload's benchmarks and dops."""
    path = Path(root) / "hbo_plans.jsonl.gz"
    cache_key = _cache_key(path, runs)

    cached = _PLAN_CATALOG_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()

    subprocess.run(
        ["gzip", "-t", str(path)],
        check=True,
        capture_output=True,
    )

    benchmarks, dops = _scope(runs)
    catalog = {}

    with gzip.open(path, "rt") as source:
        for line in source:
            row = json.loads(line)

            if row["benchmark"] not in benchmarks or row["dop"] not in dops:
                continue

            # plan_id hashes the full EXPLAIN JSON, so an identical plan at two
            # dops maps to the same entry.
            catalog[(row["query"], row["plan_id"])] = row["explain"]["Plan"]

    _PLAN_CATALOG_CACHE[cache_key] = catalog

    return catalog.copy()


def load_default_signatures(
    runs,
    root: str | Path = "datasets/hbo_bench",
) -> dict[str, tuple]:
    """Logical signature of every query's default plan (the workload default)."""
    path = Path(root) / "hbo_plans.jsonl.gz"
    cache_key = _cache_key(path, runs) + (getattr(runs, "default_dop", None),)

    cached = _DEFAULT_SIGNATURE_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()

    catalog = load_plan_catalog(runs, root)
    defaults = runs.frame.loc[runs.frame["is_default"]]

    signatures: dict[str, tuple] = {}
    missing = []

    for query, plan_id in zip(defaults["query"], defaults["plan_id"]):
        plan = catalog.get((query, plan_id))
        if plan is None:
            missing.append(query)
        else:
            signatures[query] = logical_plan_signature(plan)

    if missing:
        raise ValueError(f"Missing default plans: {sorted(missing)}")

    _DEFAULT_SIGNATURE_CACHE[cache_key] = signatures

    return signatures.copy()

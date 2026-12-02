import gzip
import json

import subprocess

from pathlib import Path
from typing import Any
from fcahbo.io.hbo import HboRuns

_DEFAULT_SIGNATURE_CACHE = {}
_PLAN_CATALOG_CACHE = {}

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


def load_default_signatures(
    runs: HboRuns,
    root: str | Path = "datasets/hbo_bench",
) -> dict[str, tuple]:
    """Load logical signatures for the adapter's default plans."""
    defaults = runs.frame.loc[runs.frame["hintset"] == 0]
    targets = set(zip(defaults["query"], defaults["plan_id"]))

    signatures: dict[str, tuple] = {}
    path = Path(root) / "hbo_plans.jsonl.gz"

    plans_path = path
    
    stat = plans_path.stat()

    cache_key = (
        str(path.resolve()),
        stat.st_size,
        stat.st_mtime_ns,
    )

    cached = _DEFAULT_SIGNATURE_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()

    subprocess.run(
        ["gzip", "-t", str(path)],
        check=True,
        capture_output=True,
    )

    with gzip.open(path, "rt") as source:
        for line in source:
            row = json.loads(line)

            if (
                row["benchmark"] != runs.benchmark
                or row["dop"] != runs.dop
            ):
                continue

            key = (row["query"], row["plan_id"])

            if key in targets:
                signatures[row["query"]] = logical_plan_signature(
                    row["explain"]["Plan"]
                )

    missing = set(defaults["query"]) - set(signatures)

    if missing:
        raise ValueError(
            f"Missing default plans: {sorted(missing)}"
        )

    _DEFAULT_SIGNATURE_CACHE[cache_key] = signatures

    return signatures.copy()

def load_plan_catalog(
    runs: HboRuns,
    root: str | Path = "datasets/hbo_bench",
) -> dict[tuple[str, str], dict]:
    path = Path(root) / "hbo_plans.jsonl.gz"
    stat = path.stat()

    cache_key = (
        str(path.resolve()),
        runs.benchmark,
        runs.dop,
        stat.st_size,
        stat.st_mtime_ns,
    )

    cached = _PLAN_CATALOG_CACHE.get(cache_key)
    if cached is not None:
        return cached.copy()

    subprocess.run(
        ["gzip", "-t", str(path)],
        check=True,
        capture_output=True,
    )

    catalog = {}

    with gzip.open(path, "rt") as source:
        for line in source:
            row = json.loads(line)

            if (
                row["benchmark"] != runs.benchmark
                or row["dop"] != runs.dop
            ):
                continue

            key = (row["query"], row["plan_id"])
            catalog[key] = row["explain"]["Plan"]

    _PLAN_CATALOG_CACHE[cache_key] = catalog
    
    return catalog.copy()
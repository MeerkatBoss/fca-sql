"""Fit fcahbo guards and record per-mask decisions, including strict FCA evidence."""

import copy
import shutil
import time
import sys
import gzip
import json
import gc
from pathlib import Path
from unittest.mock import patch
import numpy as np
from bitarray import frozenbitarray
import fcahbo.fca as fca
from fcahbo.policies import Decision
from fcahbo.io.hbo import HboRuns
from port_eval import DATA, CACHE, STOCK, BENCH, design, split_ids, save


def prepare(target):
    import pandas as pd

    target.mkdir(exist_ok=True, parents=True)
    raw = pd.read_parquet(DATA / "hbo_runs.parquet")
    wanted = set(
        raw.loc[raw.hintset.eq(0), ["query", "dop", "plan_id"]].itertuples(index=False, name=None)
    )
    shutil.copyfile(DATA / "hbo_queries_sql.csv", target / "hbo_queries_sql.csv")
    filename = "hbo_plans.jsonl.gz"
    with gzip.open(DATA / filename, "rb") as src, gzip.open(target / filename, "wb") as dst:
        for line in src:
            r = json.loads(line)
            key = r["query"], r["dop"], r["plan_id"]
            if key in wanted:
                dst.write(line)
                wanted.remove(key)
    assert not wanted


native = fca.cp.list_stable_extents_via_gsofia


def intersections(attribute_extents, n_objects, min_supp, min_delta_stability):
    # At support 3 and delta 1, every frequent closed extent qualifies.
    assert min_supp == 3 and min_delta_stability == 1
    if not attribute_extents:
        return {frozenbitarray("1" * n_objects)}
    mat = np.array([v.tolist() for v in attribute_extents], bool).T
    found = fca.enumerate_extents(mat)
    return {frozenbitarray(format(e, f"0{n_objects}b")[::-1]) for e in found}


def train_guards(k, dop, split, root, fast=True, fresh=False):
    """Fixed training catalogue per DOP, including every arm used by a port."""
    path = CACHE / f"fca_{split}_{dop}_{k}.parquet"
    if path.exists() and not fresh:
        return
    start = time.monotonic()
    print("Training", path, flush=True)
    train, test = split_ids(design()[0][split], k)
    runs = [HboRuns(DATA, b, dop) for b in BENCH]
    arms = tuple(range(1, 128)) if dop == 64 else STOCK[1:]

    def mine(*args, **kwargs):
        if not fast:
            return native(*args, **kwargs)
        result = intersections(*args, **kwargs)
        if k == 1 and dop == 1 and mine.calls in (0, len(arms)):
            assert result == native(*args, **kwargs)
            print("Matched gSofia", mine.calls, len(result), flush=True)
        mine.calls += 1
        if mine.calls % 25 == 0:
            print(path, mine.calls, round(time.monotonic() - start, 1), flush=True)
        return result

    mine.calls = 0
    with patch.object(fca.cp, "list_stable_extents_via_gsofia", mine):
        lazy = fca.FcaGuard(runs, train, method="strict_lazy", arms=arms, root=root)
        cost = fca.FcaGuard(runs, train, method="cost", arms=arms, weighting="sqrt", root=root)
    # Identical trained blocks. Only the fallback in FcaGuard.decide changes.
    strict = copy.copy(lazy)
    strict._method = "strict"
    rate = copy.copy(lazy)
    rate._method = "strict_rate"

    def intent(model, rule):
        return " & ".join(model._vocabulary[j] for j in sorted(rule)) or "(all)"

    rows = []
    for q in test:
        for h in (0, *arms):
            c = (h, dop)
            verdict = strict.decide(q, c)
            lazy_v = lazy.decide(q, c)
            rate_v = rate.decide(q, c)
            cost_v = cost.decide(q, c)
            assert Decision.ABSTAIN not in (lazy_v, rate_v, cost_v)
            if verdict != Decision.ABSTAIN:
                assert verdict == lazy_v == rate_v
            pos = []
            neg = []
            exception = None
            base = None
            if h and not lazy._instances[lazy._owner[q]].get(q, h).same_plan_as_default:
                attrs = lazy._attributes(q, h)
                present = {lazy._index[a] for a in attrs if a in lazy._index}
                blk = lazy._blocks[h]
                pos = [intent(lazy, r) for r in blk.positive if r <= present]
                neg = [intent(lazy, r) for r in blk.negative if r <= present]
                assert (verdict == Decision.VETO) == (bool(pos) and not neg)
                assert (verdict == Decision.ALLOW) == (bool(neg) and not pos)
                cb = cost._blocks[h]
                base = cb.block_default
                seen = {cost._index[a] for a in attrs if a in cost._index}
                exception = next((intent(cost, r) for r in cb.rules if r <= seen), None)
                assert (cost_v == Decision.VETO) == (base != (exception is not None))
            rows.append(
                dict(
                    query=q,
                    hintset=h,
                    dop=dop,
                    fold=k,
                    split=split,
                    strict=verdict.value,
                    lazy=lazy_v.value,
                    rate=rate_v.value,
                    cost=cost_v.value,
                    positive=pos,
                    negative=neg,
                    exception=exception,
                    block_default=base,
                )
            )
    save(rows, path)
    print("Saved", path, round(time.monotonic() - start, 1), flush=True)
    gc.collect()


def pool(group, root, fast=True, fresh=False):
    tasks = [
        (k, d, s)
        for s, dops in [("family", (1, 16, 64)), ("query", (64,))]
        for d in dops
        for k in range(1, 6)
    ]
    for i in group:
        train_guards(*tasks[i], root, fast, fresh)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]))
    else:
        pool(list(range(int(sys.argv[1]), 20, int(sys.argv[2]))), Path(sys.argv[3]))

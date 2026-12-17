"""Cross-check every choice through GuardedPolicy, and every ceiling by direct search."""

import pandas as pd
from port_eval import CACHE, OUT, design
from fcahbo.ports.fastgres import HBO_TO_FASTGRES
from fcahbo.policies import Decision, GuardedPolicy
from fcahbo.policies import AllowAll
from types import SimpleNamespace
import itertools

frames = pd.read_parquet(OUT / "decisions.parquet")
folds, menus = design()
key = ["split", "dop", "fold", "query", "hintset"]


def collect(glob):
    return pd.concat([pd.read_parquet(f) for f in CACHE.glob(glob)]).set_index(key)


verdicts = collect("fca*parquet").join(collect("base*parquet"), validate="1:1")
labels = ["strict", "lazy", "rate", "cost", "gbdt", "unseen"]
verdicts = verdicts[labels].to_dict("index")
rnks = {}
for file in itertools.chain(
    CACHE.glob("bao*.parquet"), CACHE.glob("HERO*.parquet"), CACHE.glob("FASTgres*.parquet")
):
    for r in pd.read_parquet(file).itertuples():
        rnks[r.split, r.selector, r.dop, r.query] = r
elapsed = {}
df = pd.read_parquet("datasets/hbo_bench/hbo_runs.parquet")
for r in df.itertuples():
    elapsed[r.query, r.dop, r.hintset] = 2 * r.default_exec_ms if r.timed_out else r.exec_ms
modes = dict(
    zip(
        ["FCA allow", "FCA block", "FCA lazy", "FCA rate", "FCA cost", "GBDT", "Unseen"],
        ["strict", *labels],
    )
)
for i, row in enumerate(frames.itertuples(), 1):
    q, d, k, g = row.query, row.dop, row.fold, row.guard
    r = rnks[row.split, row.selector, d, q]
    sel = SimpleNamespace(rank=lambda q: [(int(h), d) for h in r.ranking])
    if g == "Bare":
        guard = AllowAll()
    elif g.startswith("Eraser"):
        winner = r.eraser if g == "Eraser" else r.eraser_s1
        guard = SimpleNamespace(
            decide=lambda q, c: Decision.ALLOW if c[0] == winner else Decision.VETO
        )
    else:
        guard = SimpleNamespace(
            decide=lambda q, c: Decision(verdicts[row.split, d, k, q, c[0]][modes[g]])
        )
    mode = "veto_only" if g == "FCA allow" else "strict"
    opt = "next" if g.startswith("Eraser") else "default"
    actual = GuardedPolicy(sel, guard, mode=mode, on_veto=opt)(q) or (0, d)
    assert actual[0] == row.chosen and row.exec_ms == elapsed[q, d, actual[0]], row
    all_masks = range(128)
    masks = menus[k].get(row.selector, HBO_TO_FASTGRES if row.selector == "FASTgres" else all_masks)
    permitted = [
        h
        for h in masks
        if guard.decide(q, (h, d)) == Decision.ALLOW
        or (mode == "veto_only" and guard.decide(q, (h, d)) == Decision.ABSTAIN)
    ]
    assert min(elapsed[q, d, h] for h in permitted) == row.oracle
    assert min(elapsed[q, d, h] for h in masks) == row.same
    assert min(elapsed[q, d, h] for h in all_masks) == row.best128
    assert (
        min(elapsed[q, d, h] for h in permitted if h == 0 or h in r.ranking) == row.offered_oracle
    )
print("Independently checked", i, "GuardedPolicy decisions, times and four oracle definitions")

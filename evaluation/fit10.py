"""Refit FCA on the archive's out-of-family folds. Run from project root."""

import gzip, json, itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from fcahbo.features.fca_attrs import (
    load_sql_attributes,
    plan_info,
    plan_attrs,
    hint_attrs,
    cross_attrs,
    family,
)
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "datasets/hbo_bench"
CACHE = HERE.parent / "results/09/cache"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True, parents=True)
BENCH = ("JOB", "SQ")
STOCK = (
    0,
    64,
    34,
    98,
    32,
    3,
    5,
    19,
    99,
    33,
    96,
    2,
    66,
    37,
    53,
    20,
    49,
    1,
    21,
    18,
    48,
    65,
    67,
    36,
    101,
    35,
)
MENUS = ("Stock 5", "Stock 8", "Learned 8", "Stock 26")


def bits(x):
    while x:
        b = x & -x
        yield b.bit_length() - 1
        x -= b


def prepare():
    raw = pd.read_parquet(DATA / "hbo_runs.parquet")
    changed = raw.loc[raw.hintset.ne(0) & ~raw.same_plan_as_default]
    g = [family(b, q) for b, q in zip(changed.benchmark, changed["query"])]
    folds = {
        g[i]: k
        for k, (_, ix) in enumerate(GroupKFold(5).split(g, groups=g), 1)
        for i in ix
    }
    raw = raw[raw.benchmark.isin(["JOB", "SQ"]) & raw.hintset.isin(STOCK)].copy()
    raw["fold"] = [folds[family(b, q)] for b, q in zip(raw.benchmark, raw["query"])]
    raw["sec"] = raw.exec_ms.fillna(2 * raw.default_exec_ms) / 1000
    assert raw.sec.gt(0).all() and raw.exec_ms.isna().equals(raw.timed_out)
    sql = load_sql_attributes(DATA)
    wanted = {(r.query, r.dop, r.plan_id) for r in raw[raw.hintset == 0].itertuples()}
    plans = {}
    with gzip.open(DATA / "hbo_plans.jsonl.gz") as f:
        for line in f:
            p = json.loads(line)
            if (p["query"], p["dop"], p["plan_id"]) in wanted:
                plans[p["query"], p["dop"]] = plan_info(p["explain"]["Plan"])
    base = {}
    for r in raw[raw.hintset == 0].itertuples():
        base[r.query, r.dop] = sql[r.benchmark, r.query] | plan_attrs(
            plans[r.query, r.dop]
        )
    raw.to_parquet(OUT / "times.parquet", index=False)
    return raw, plans, base


def fit(train, test, attrs):
    groups = train["query"].tolist()
    y = (train.sec > 1.2 * train.default_exec_ms / 1000).tolist()
    loss = np.maximum(0, train.sec.to_numpy() - train.default_exec_ms.to_numpy() / 1000)
    names = sorted(set().union(*(attrs[q, h] for q, h in zip(groups, train.hintset))))
    code = {n: 1 << j for j, n in enumerate(names)}

    def pack(frame):
        return [
            sum(code.get(n, 0) for n in attrs[q, h])
            for q, h in zip(frame["query"], frame.hintset)
        ]

    rows, probes = pack(train), pack(test)
    full = (1 << len(rows)) - 1
    pos = sum(1 << i for i, v in enumerate(y) if v)
    cols = [0] * len(names)
    for i, r in enumerate(rows):
        for j in bits(r):
            cols[j] |= 1 << i

    def extent(intent):
        e = full
        for j in bits(intent):
            e &= cols[j]
        return e

    freq = sorted({c for c in cols if c.bit_count() >= 3})
    pool = set(freq)
    for a, b in itertools.combinations(freq, 2):
        e = a & b
        if e.bit_count() >= 3:
            pool.add(e)
    pure = [[], []]
    for e in sorted(pool):
        if e & pos and e & ~pos:
            continue
        ix = list(bits(e))
        if len({groups[i] for i in ix}) < 3:
            continue
        intent = rows[ix[0]]
        for i in ix[1:]:
            intent &= rows[i]
        assert extent(intent) == e
        pure[int(bool(e & pos))].append((e, intent))

    def select(cls, score):
        left = pure[cls].copy()
        unseen = full
        rules = []
        for _ in range(8):

            def key(item):
                e, t = item
                fresh = e & unseen
                count = fresh.bit_count()
                value = sum(loss[i] for i in bits(fresh)) if cls and score else count
                return value, count, e.bit_count(), -t.bit_count(), -t

            if not left:
                break
            e, t = max(left, key=key)
            if not e & unseen:
                break
            unseen &= ~e
            rules.append(t)
        return rules

    safe = select(0, False)
    veto = [select(1, x) for x in (False, True)]
    distinct = set(rows)
    cache = {}

    def vote(t):
        patterns = {t & r for r in distinct}
        es = set()
        for p in patterns:
            if p not in cache:
                cache[p] = extent(p)
            es.add(cache[p])
        rates = [
            (e & pos).bit_count() / e.bit_count()
            for e in sorted(es)
            if e.bit_count() >= 3
        ]
        return sum(rates) / len(rates) if rates else sum(y) / len(y) if y else 0.5

    def hit(t, rules):
        return any(t & r == r for r in rules)

    result = []
    for t in probes:
        s = hit(t, safe)
        a, b = [hit(t, v) for v in veto]
        result.append((s, a, b, vote(t) if not s and not (a and b) else np.nan))
    return pd.DataFrame(
        result, index=test.index, columns=["safe", "support", "score", "vote"]
    )


def job(args):
    d, k = args
    raw = R[R.dop == d].copy()
    times = R[R.fold != k].pivot(
        index=["query", "dop"], columns="hintset", values="sec"
    )
    chosen = list(STOCK[:5])
    while len(chosen) < 8:
        left = [h for h in STOCK if h not in chosen]
        best = times[chosen].min(axis=1).to_numpy()[:, None]
        chosen.append(
            left[
                np.log(best / np.minimum(best, times[left].to_numpy()))
                .sum(axis=0)
                .argmax()
            ]
        )
    tr = raw[(raw.fold != k) & ~raw.same_plan_as_default & (raw.hintset != 0)]
    te = raw[(raw.fold == k) & (raw.hintset != 0)]
    simple = {(q, h): B[q, d] for q, h in zip(raw["query"], raw.hintset)}
    joint = {
        (q, h): v | hint_attrs(h) | cross_attrs(P[q, d], h)
        for (q, h), v in simple.items()
    }
    single = pd.concat(
        [fit(tr[tr.hintset == h], te[te.hintset == h], simple) for h in STOCK[1:]]
    )
    rows = []
    for m, menu in zip(
        ["Stock5", "Stock8", "Learned8", "Stock26"],
        [STOCK[:5], STOCK[:8], chosen, STOCK],
    ):
        rank = pd.read_parquet(CACHE / f"bao_{d}_{k}_{m}.parquet")
        assert (
            set(rank["query"]) == set(te["query"])
            and rank.ranking.map(lambda x: sorted(x) == sorted(menu)).all()
        )
        test = te[te.hintset.isin(menu)]
        shared = fit(tr[tr.hintset.isin(menu)], test, joint)
        for per, f in enumerate([shared, single.loc[test.index]]):
            rows.append(
                test[["query", "hintset"]]
                .join(f)
                .assign(per=per, menu=m, dop=d, fold=k)
            )
    pd.concat(rows).to_parquet(OUT / f"hits_{d}_{k}.parquet", index=False)
    print(d, k, chosen, flush=True)


if __name__ == "__main__":
    import multiprocessing as mp

    R, P, B = prepare()
    with ProcessPoolExecutor(5, mp_context=mp.get_context("fork")) as ex:
        list(ex.map(job, itertools.product([1, 16, 64], range(1, 6))))

"""Rebuild the held-out rankings and guard decisions consumed by notebook 09.

Run from the project root. Each shard is written only after all of its fits succeed.
Use --fresh to replace shards when changing the data, dependencies or settings.
"""

from pathlib import Path
import argparse
import contextlib
import gc
import json
import os
import time
import tempfile
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold
from fcahbo.features.fca_attrs import family
from fcahbo.io.hbo import HboWorkload, DOPS
from fcahbo.policies import GuardedPolicy
from fcahbo.ports.bao import BaoSelector, parse_arms, bao_root
from fcahbo.ports.eraser import EraserGuard
from fcahbo.ports.fastgres import FastgresSelector, fastgres_root
from fcahbo.ports.hero import HeroSelector

DATA = Path("datasets/hbo_bench")
OUT = Path("results/09")
CACHE = OUT / "cache"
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


def design():
    raw = pd.read_parquet(DATA / "hbo_runs.parquet")
    fam = {q: family(b, q) for b, q in raw[["benchmark", "query"]].drop_duplicates().values}
    changed = raw.loc[raw.hintset.ne(0) & ~raw.same_plan_as_default]
    group = changed["query"].map(fam)
    by_family = {
        f: k
        for k, (_, ix) in enumerate(GroupKFold(5).split(group, groups=group), 1)
        for f in set(group.iloc[ix])
    }
    df = raw[raw.benchmark.isin(BENCH)]
    qids = sorted(df["query"].unique())
    folds = {q: by_family[fam[q]] for q in qids}
    random = {
        qids[i]: k
        for k, (_, ix) in enumerate(KFold(5, shuffle=True, random_state=42).split(qids), 1)
        for i in ix
    }
    times = df.pivot(index=["benchmark", "query", "dop"], columns="hintset", values="exec_ms")
    times = times.apply(lambda col: col.fillna(2 * times[0]))
    menus = {}
    for k in range(1, 6):
        training = times.loc[times.index.get_level_values("query").map(folds) != k]
        chosen = list(STOCK[:5])
        best = training[chosen].min(axis=1).to_numpy()
        while len(chosen) < 8:
            left = [a for a in STOCK if a not in chosen]
            fast = np.minimum(best[:, None], training[left].to_numpy())
            j = np.log(best[:, None] / fast).sum(axis=0).argmax()
            chosen.append(left[j])
            best = fast[:, j]
        menus[k] = dict(zip(MENUS, [STOCK[:5], STOCK[:8], tuple(chosen), STOCK]))
    return {"family": folds, "query": random}, menus


def split_ids(folds, k):
    return [q for q, v in folds.items() if v != k], [q for q, v in folds.items() if v == k]


def save(rows, path):
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    tmp.replace(path)


def bao(dop, fresh=False, only=None, folds=range(1, 6)):
    """Bao's port supplies the original TCNN. Each Eraser instance uses that same fit."""
    import torch

    torch.set_num_threads(1)
    assert tuple(parse_arms(bao_root() / "pg_extension/bao_planner.h")) == STOCK
    splits, menus = design()
    w = HboWorkload(DATA, BENCH, dop)
    for k in folds:
        train, test = split_ids(splits["family"], k)
        for menu, arms in menus[k].items():
            if only and menu != only:
                continue
            path = CACHE / f"bao_{dop}_{k}_{menu.replace(' ', '')}.parquet"
            if path.exists() and not fresh:
                continue
            start = time.monotonic()
            print("Fitting", path, flush=True)
            with open(os.devnull, "w") as log, contextlib.redirect_stdout(log):
                sel = BaoSelector(w, train, arms=arms, seed=0)
                ranks = {q: sel.rank(q) for q in test}
                erasers = {}
                for stage in ("none", "all"):
                    guard = EraserGuard(w, train, sel, stage1=stage)
                    policy = GuardedPolicy(sel, guard, on_veto="next")
                    erasers[stage] = {q: policy(q)[0] for q in test}
                    assert all(guard.choice(q)[0] == erasers[stage][q] for q in test)
                    del guard, policy
                    gc.collect()
            rows = []
            for q in test:
                rank = [int(h) for h, d in ranks[q]]
                assert set(rank) == set(arms) and len(arms) == len(rank)
                rows.append(
                    dict(
                        split="family",
                        selector=menu,
                        dop=dop,
                        fold=k,
                        query=q,
                        ranking=rank,
                        eraser=erasers["none"][q],
                        eraser_s1=erasers["all"][q],
                        plans=sel.training_plans_,
                        skipped=sel.skipped_training_plans_,
                    )
                )
            save(rows, path)
            del sel
            gc.collect()
            print("Saved", path, round(time.monotonic() - start, 1), "s", flush=True)


def fastgres_sql():
    """Unquote integer IDs in SQ, expand integer IN lists to equivalent equalities."""
    import re

    def expand(match):
        col, items = match.groups()
        ids = re.findall(r"\d+", items)
        return "(" + " OR ".join(f"{col} = {int(i)}" for i in ids) + ")"

    pat = r"(?i)\b(it\d*\.id)\s+in\s*\((\s*'\d+'(?:\s*,\s*'\d+')*\s*)\)"
    return {
        q: re.sub(pat, expand, sql) if b == "SQ" else sql
        for b, q, sql in pd.read_csv(DATA / "hbo_queries_sql.csv").itertuples(index=False)
    }


def sparse(name, fresh=False):
    """The two partial rankers are scored on the same held-out queries as Bao at DOP 64."""
    splits, _ = design()
    w = HboWorkload(DATA, BENCH, 64)
    if name == "FASTgres":
        from fcahbo.ports.fastgres import _load

        m = _load(fastgres_root())
        stats = json.loads((OUT / "imdb_stats.json").read_text())
        enc = {}
        for t, cols in stats["ranks"].items():
            enc[t] = {}
            for c, values in cols.items():
                encoder = m.utility.MyLabelEncoder()
                encoder.encoder = values["rank"]
                encoder.classes_ = range(values["n"])
                enc[t][c] = encoder
        db = (stats["minmax"], enc, stats["wildcards"])
    for split, folds in splits.items():
        path = CACHE / f"{name}_{split}.parquet"
        if path.exists() and not fresh:
            continue
        rows = []
        for k in range(1, 6):
            train, test = split_ids(folds, k)
            with open(os.devnull, "w") as log, contextlib.redirect_stdout(log):
                sel = (
                    HeroSelector(w, train)
                    if name == "HERO"
                    else FastgresSelector(w, train, db_info=db, sql=fastgres_sql())
                )
                for q in test:
                    rank = sel.rank(q)
                    if name == "HERO":
                        expected = sel.hero_predict(q)
                    else:
                        from fcahbo.ports.fastgres import fastgres_to_hbo

                        expected = (fastgres_to_hbo(sel.prediction(q)), 64)
                    assert (rank[0] if rank else (0, 64)) == expected
                    assert all(d == 64 for h, d in rank)
                    rows.append(
                        dict(
                            split=split,
                            selector=name,
                            dop=64,
                            fold=k,
                            query=q,
                            ranking=[int(h) for h, d in rank],
                        )
                    )
            print(name, split, k, len(rows), "queries", flush=True)
        save(rows, path)


def baselines(dop, fresh=False):
    from fcahbo.guards import GbdtRegressionGuard, UnseenFeatureGuard

    w = HboWorkload(DATA, BENCH, dop)
    for split, folds in design()[0].items():
        if dop != 64 and split == "query":
            continue
        path = CACHE / f"base_{split}_{dop}.parquet"
        if path.exists() and not fresh:
            continue
        rows = []
        for k in range(1, 6):
            train, test = split_ids(folds, k)
            gbdt = GbdtRegressionGuard(w, train)
            unseen = UnseenFeatureGuard(w, train)
            for q in test:
                for h in range(128) if dop == 64 else STOCK:
                    rows.append(
                        dict(
                            query=q,
                            hintset=h,
                            dop=dop,
                            fold=k,
                            split=split,
                            gbdt=gbdt.decide(q, (h, dop)).value,
                            unseen=unseen.decide(q, (h, dop)).value,
                        )
                    )
            print("Baselines", dop, split, k, flush=True)
        save(rows, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["bao", "HERO", "FASTgres", "baselines", "fca"])
    parser.add_argument("--dop", type=int, choices=DOPS, default=64)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument(
        "--native-miner", action="store_true", help="Use Caspailleur gSofia in every fit"
    )
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.method == "bao":
        bao(args.dop, args.fresh)
    elif args.method == "baselines":
        baselines(args.dop, args.fresh)
    elif args.method == "fca":
        from guard_eval import prepare, train_guards

        with tempfile.TemporaryDirectory() as tmp:
            prepare(Path(tmp))
            for split in ["family", "query"] if args.dop == 64 else ["family"]:
                for k in range(1, 6):
                    train_guards(k, args.dop, split, Path(tmp), not args.native_miner, args.fresh)
    else:
        sparse(args.method, args.fresh)


if __name__ == "__main__":
    main()

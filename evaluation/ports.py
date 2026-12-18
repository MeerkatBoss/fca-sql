"""Refit the frozen guard variants on the native arm spaces of two selectors."""

from .fit10 import *
from .baselines import LGBMClassifier, hint_plan_features


def run(name, split, raw, base, info):
    ranks = pd.read_parquet(CACHE / f"{name}_{split}.parquet").set_index("query")
    assert ranks.index.is_unique and len(ranks) == 153 and ranks.dop.eq(64).all()
    data = raw.copy()
    if name == "FASTgres":
        data = data[(data.hintset & 8) == 0].copy()
    data["fold"] = data["query"].map(ranks.fold)
    assert data.fold.notna().all()
    if split == "family":
        assert (data.fold == data["query"].map(family_ids)).all()
    data["proposed"] = [
        h in ranks.at[q, "ranking"] for q, h in zip(data["query"], data.hintset)
    ]
    data["order"] = [
        list(ranks.at[q, "ranking"]).index(h) if p else 999
        for q, h, p in zip(data["query"], data.hintset, data.proposed)
    ]
    assert data.proposed.sum() == sum(map(len, ranks.ranking))
    simple = {(q, h): base[q, 64] for q, h in zip(data["query"], data.hintset)}
    joint = {
        (q, h): v | hint_attrs(h) | cross_attrs(info[q, 64], h)
        for (q, h), v in simple.items()
    }
    for key in ["GBDT", "shared", "support", "score"]:
        data[key] = data.hintset.eq(0)
    for k in range(1, 6):
        tr = data[(data.fold != k) & ~data.same_plan_as_default & data.hintset.ne(0)]
        te = data[(data.fold == k) & data.proposed & data.hintset.ne(0)]
        if te.empty:
            continue
        model = LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            random_state=42,
            n_jobs=1,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )
        model.fit(hint_plan_features(tr), tr.sec > 1.2 * (tr.default_exec_ms / 1000))
        data.loc[te.index, "GBDT"] = (
            model.predict_proba(hint_plan_features(te))[:, 1] < 0.5
        )
        shared = fit(tr, te, joint)
        data.loc[te.index, "shared"] = shared.safe & ~shared.support
        for h, sub in te.groupby("hintset"):
            f = fit(tr[tr.hintset == h], sub, simple)
            for key in ["support", "score"]:
                data.loc[sub.index, key] = f.safe & ~f[key]
        print(name, split, k, flush=True)
    data[data.proposed | data.hintset.eq(0)].sort_values(["query", "order"]).to_parquet(
        OUT / f"{name}_{split}.parquet", index=False
    )


if __name__ == "__main__":
    t, info, base = prepare()
    family_ids = t.groupby("query").fold.first()
    raw = pd.read_parquet(DATA / "hbo_runs.parquet")
    raw = raw[raw.benchmark.isin(BENCH) & raw.dop.eq(64)].copy()
    raw["sec"] = raw.exec_ms.fillna(2 * raw.default_exec_ms) / 1000
    for name in ["FASTgres", "HERO"]:
        for split in ["family", "query"]:
            run(name, split, raw, base, info)

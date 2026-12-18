"""Estimate severe regression probabilities independently of Bao's ranking."""

from lightgbm import LGBMClassifier
from fcahbo.features.tabular import hint_plan_features
from .fit10 import OUT, CACHE
import pandas as pd
import numpy as np


def fit(raw, d, menu):
    rows = []
    for k in range(1, 6):
        rank = pd.read_parquet(CACHE / f"bao_{d}_{k}_{menu}.parquet")
        arms = set(rank.ranking.iloc[0])
        assert rank.ranking.map(lambda x: set(x) == arms).all()
        frame = raw[raw.hintset.isin(arms - {0})]
        train = frame[(frame.fold != k) & ~frame.same_plan_as_default]
        test = frame[frame.fold == k]
        assert set(test["query"]) == set(rank["query"])
        assert set(train["query"]).isdisjoint(test["query"])
        X, Z = map(hint_plan_features, (train, test))
        assert np.isfinite(X).all().all() and np.isfinite(Z).all().all()
        y = train.sec > 1.2 * (train.default_exec_ms / 1000)
        models = {
            "GBDT": LGBMClassifier(
                n_estimators=100,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=20,
                random_state=42,
                n_jobs=1,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
            ),
        }
        result = test[["query", "hintset", "fold", "dop"]].assign(menu=menu)
        for name, model in models.items():
            result[name] = model.fit(X, y).predict_proba(Z)[:, 1]
        rows.append(result)
    return pd.concat(rows)


if __name__ == "__main__":
    from .evaluate10 import menus

    raw = pd.read_parquet(OUT / "times.parquet")
    for d in (1, 16, 64):
        pd.concat([fit(raw[raw.dop == d], d, m) for m in menus]).to_parquet(
            OUT / f"probabilities_{d}.parquet", index=False
        )

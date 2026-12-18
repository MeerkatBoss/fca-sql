"""Audit exported times, reference alignment and both versions of R and B."""

import numpy as np
import pandas as pd
from .fit10 import DATA, CACHE, OUT
from .evaluate10 import hero

a = pd.read_csv(OUT / "policy-times.csv", float_precision="round_trip")
m = pd.read_csv(OUT / "metrics.csv")
dims = ["selector", "split", "dop", "menu", "mode"]
raw = pd.read_parquet(DATA / "hbo_runs.parquet").set_index(["dop", "query", "hintset"])
z = raw.loc[pd.MultiIndex.from_frame(a[["dop", "query", "mask"]])]
np.testing.assert_allclose(z.exec_ms.fillna(2 * z.default_exec_ms) / 1000, a.seconds)
np.testing.assert_allclose(z.default_exec_ms / 1000, a.default_s)
assert np.array_equal(a.timeout, z.timed_out)
assert not a.duplicated(dims + ["policy", "query"]).any()
assert a.allowed.ge(1).all()
assert not a.policy.str.contains("Logistic|shortlist").any()
for config, group in a.groupby(dims):
    s, split, d, menu, mode = config
    if mode == "Oracle":
        assert (group.seconds <= group.default_s).all() and (
            group.seconds >= group.oracle_s
        ).all()
        continue
    base = group[group.policy == "Bare " + s].set_index("query")
    assert len(base) == 153 and (group["query"].map(base.seconds) == group.bare_s).all()
    if s != "Bao":
        cache = pd.read_parquet(CACHE / f"{s}_{split}.parquet").set_index("query")
        for q, row in base.iterrows():
            ranks = cache.at[q, "ranking"]
            assert row["mask"] == (ranks[0] if len(ranks) else 0)
            assert row.fold == cache.at[q, "fold"]
    else:
        assert (
            len(group.policy.unique()) == 37
            and not group.policy.str.contains("FASTgres|HERO").any()
        )
    for label, f in group.groupby("policy"):
        assert len(f) == 153
        r = m.set_index(dims + ["Policy"]).loc[(*config, label)]
        for idx in (0, 2):

            def totals(x):
                delta = x - f.default_s if idx == 0 else np.log(x / f.default_s)
                return delta[delta > 0].sum(), -delta[delta < 0].sum()

            loss, benefit = totals(f.seconds)
            ref_loss, ref_benefit = totals(f.bare_s)
            np.testing.assert_allclose(
                [r[k] for k in hero[idx : idx + 2]],
                [
                    100 * (1 - loss / ref_loss) if ref_loss else np.nan,
                    100 * benefit / ref_benefit if ref_benefit else np.nan,
                ],
                atol=1e-8,
                equal_nan=True,
            )
print(len(a), "timings verified,", len(m), "aggregate rows")

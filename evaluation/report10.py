"""Reconstruct every displayed value from the per-query CSV."""

from .evaluate10 import *
from pathlib import Path
import json

df = pd.read_csv(OUT / "policy-times.csv", float_precision="round_trip")
dims = ["selector", "split", "dop", "menu", "mode"]
data = {}
coverage = {}
tables = []
ranks = []
for config, group in df.groupby(dims, sort=False):
    selector, split, d, m, mode = config
    coverage["|".join(map(str, config))] = int(
        group.groupby("query").ranked.first().gt(0).sum()
    )
    rows = []
    for policy, block in group.groupby("policy", sort=False):
        assert len(block) == block["query"].nunique() == 153
        x = measure(
            *(
                block[k].to_numpy()
                for k in ["seconds", "default_s", "bare_s", "oracle_s", "allowed"]
            ),
            mode
        )
        rows.append(dict(Policy=policy, **x))
    table = pd.DataFrame(rows)
    data["|".join(map(str, config))] = json.loads(
        table.to_json(orient="records", double_precision=15)
    )
    tables.append(table.assign(**dict(zip(dims, config))))
    if selector == "Bao" and mode == "Selector":
        a = table[table.Policy.str.startswith("FCA")].set_index("Policy")
        ranks.append(
            (
                a[[gain[0], gain[2]]].rank(ascending=False).mean(axis=1)
                + a[[risk[0], risk[5], risk[7]]].rank(na_option="top").mean(axis=1)
            )
            / 2
        )
assert (
    pd.concat(ranks, axis=1)
    .mean(axis=1)
    .sort_values(kind="stable")
    .head(3)
    .index.tolist()
    == TOP
)
combined = pd.concat(tables)
combined[dims + [k for k in combined.columns if k not in dims]].to_csv(
    OUT / "metrics.csv", index=False
)
(OUT / "Selector-guards.html").write_text(
    (Path(__file__).with_name("template10.html"))
    .read_text()
    .replace(
        "##DATA##",
        json.dumps([data, TOP, gain, risk, width, hero, coverage], allow_nan=False),
    )
)

from .fit10 import OUT, CACHE
import pandas as pd, numpy as np
from itertools import product

menus = ["Stock5", "Stock8", "Learned8", "Stock26"]
gain = [
    "Mean saved (s)",
    "Median saved (s)",
    "Geometric speedup (×)",
    "Median speedup (×)",
]
risk = [
    "Severe (count)",
    "Severe (% queries)",
    "Severe (% bare count)",
    "Bare severe repeated (%)",
    "New severe (count)",
    "Worst loss (s)",
    "Median loss (s)",
    "Worst slowdown (×)",
    "Median slowdown (×)",
]
width = "Allowed arms (mean)"


def capture(name, ref):
    return name.split(" (")[0] + " / " + ref + " gain (%)"


def gains(t, b):
    x = b - t
    l = np.log(b) - np.log(t)
    return np.array([x.mean(), np.median(x), np.exp(l.mean()), np.exp(np.median(l))])


def ratio(x, y):
    return 100 * x / y if abs(y) > 1e-12 else np.nan


def measure(t, b, base, oracle, allowed, mode):
    g = gains(t, b)
    out = dict(zip(gain, g))
    offset = np.array([0, 0, 1, 1])
    refs = {"oracle": oracle}
    if mode == "Selector":
        refs["bare"] = base
    for ref, rt in refs.items():
        for key, x, y in zip(gain, g - offset, gains(rt, b) - offset):
            out[capture(key, ref)] = ratio(x, y)
    out[width] = allowed.mean()
    if mode == "Selector":
        s = t > 1.2 * b
        orig = base > 1.2 * b
        r = t > b
        losses = (t - b)[r]
        factors = (t / b)[r]
        vals = [
            s.sum(),
            100 * s.mean(),
            ratio(s.sum(), orig.sum()),
            ratio((s & orig).sum(), orig.sum()),
            (s & ~orig).sum(),
        ]
        for x in [losses, factors]:
            vals.extend([x.max(), np.median(x)] if len(x) else [np.nan] * 2)
        out.update(zip(risk, vals))
        for transform in (lambda x: x, np.log):
            delta = transform(t) - transform(b)
            ref = transform(base) - transform(b)
            loss = lambda z: np.maximum(z, 0).sum()
            removed = 100 * (1 - loss(delta) / loss(ref)) if loss(ref) > 0 else np.nan
            kept = 100 * loss(-delta) / loss(-ref) if loss(-ref) > 0 else np.nan
            offset = 0 if transform is not np.log else 2
            out[hero[offset]], out[hero[offset + 1]] = removed, kept
    return out


def run(d, m):
    def read(prefix, suffix):
        return pd.concat(
            [pd.read_parquet(f"{prefix}_{d}_{k}{suffix}.parquet") for k in range(1, 6)],
            ignore_index=True,
        )

    ranks = read(CACHE / "bao", "_" + m)
    hits = read(OUT / "hits", "")
    hits = hits[hits.menu == m]
    qs = ranks["query"].to_numpy()
    assert len(set(qs)) == len(qs) == 153
    arms = np.stack(ranks.ranking)
    n, a = arms.shape
    index = pd.MultiIndex.from_arrays(
        [np.repeat(qs, a), arms.ravel()], names=["query", "hintset"]
    )
    assert index.is_unique
    raw = pd.read_parquet(OUT / "times.parquet")
    raw = raw[raw.dop == d].set_index(["query", "hintset"]).loc[index]
    times = raw.sec.to_numpy().reshape(n, a)
    timeout = raw.timed_out.to_numpy().reshape(n, a)
    default = arms == 0
    b = times[default]
    bare = times[:, 0]
    oracle = times.min(1)
    assert len(b) == n and np.all(oracle <= b)
    audit = []

    def record(mode, name, mask, idx):
        assert mask[default].all() and mask[np.arange(n), idx].all()

        def take(x):
            return x[np.arange(n), idx]

        t = take(times)
        if mode == "Oracle":
            assert np.all(t <= b) and np.all(t == np.where(mask, times, np.inf).min(1))
        audit.append(
            pd.DataFrame(
                dict(
                    query=qs,
                    fold=ranks.fold,
                    menu=m,
                    mode="Selector" if mode == "Bao" else "Oracle",
                    policy=name,
                    mask=take(arms),
                    allowed=mask.sum(1),
                    ranked=a,
                    seconds=t,
                    timeout=take(timeout),
                    default_s=b,
                    bare_s=bare,
                    oracle_s=oracle,
                )
            )
        )

    def both(name, mask, idx=None):
        record("Bao", name, mask, mask.argmax(1) if idx is None else idx)
        record("Oracle", name, mask, np.where(mask, times, np.inf).argmin(1))

    allarms = np.ones_like(default)
    record("Bao", "Bare Bao", allarms, np.zeros(n, int))
    record("Oracle", "Unrestricted", allarms, times.argmin(1))
    for label, key in [("Eraser", "eraser"), ("Eraser S1", "eraser_s1")]:
        win = arms == ranks[key].to_numpy()[:, None]
        assert win.sum() == n
        both(label, default | win, win.argmax(1))

    def guard(name, mask):
        record("Bao", name, mask, np.where(mask[:, 0], 0, default.argmax(1)))
        record("Bao", name + " pre-screen", mask, mask.argmax(1))
        record("Oracle", name, mask, np.where(mask, times, np.inf).argmin(1))

    probs = pd.read_parquet(OUT / f"probabilities_{d}.parquet")
    probs = probs[probs.menu == m].set_index(["query", "hintset"]).reindex(index)
    for name in ("GBDT",):
        prob = probs[name].to_numpy().reshape(n, a)
        assert np.array_equal(np.isnan(prob), default)
        guard(name, default | (prob < 0.5))
    for per in [0, 1]:
        f = hits[hits.per == per].set_index(["query", "hintset"]).reindex(index)
        assert f.safe.isna().sum() == n

        def flag(k):
            return f[k].eq(True).to_numpy().reshape(n, a)

        safe = flag("safe")
        vote = f.vote.to_numpy().reshape(n, a)
        for strict, score, lazy in product([0, 1], repeat=3):
            veto = flag("score" if score else "support")
            unknown = ~(safe | veto | default)
            assert np.isfinite(vote[unknown]).all()
            mask = (
                default
                | (~veto & safe)
                | (unknown & ((vote < 0.5) if lazy else not strict))
            )
            for pre in [0, 1]:
                label = " ".join(
                    filter(
                        None,
                        [
                            "FCA",
                            "per-arm" if per else "",
                            "pre-screen" if pre else "",
                            "strict" if strict else "lax",
                            "score" if score else "",
                            "lazy" if lazy else "",
                        ],
                    )
                )
                idx = (
                    mask.argmax(1)
                    if pre
                    else np.where(mask[:, 0], 0, default.argmax(1))
                )
                record("Bao", label, mask, idx)
                if not pre:
                    record(
                        "Oracle", label, mask, np.where(mask, times, np.inf).argmin(1)
                    )
    return pd.concat(audit).assign(selector="Bao", split="family", dop=d)


hero = [
    "Removed regression · absolute (%)",
    "Kept benefit · absolute (%)",
    "Removed regression · relative (%)",
    "Kept benefit · relative (%)",
]
TOP = [
    "FCA per-arm pre-screen strict",
    "FCA per-arm pre-screen strict score",
    "FCA pre-screen strict",
]


def native(name, split):
    data = pd.read_parquet(OUT / f"{name}_{split}.parquet")
    records = []
    for q, g in data.groupby("query"):
        g = g.sort_values("order")
        b = g[g.hintset == 0].sec.item()
        assert len(g.hintset.unique()) == len(g)
        for label, key in [
            ("Bare " + name, None),
            ("GBDT", "GBDT"),
            ("GBDT pre-screen", "GBDT"),
            *zip(TOP, ["support", "score", "shared"]),
        ]:
            eligible = g if key is None else g[g[key]]
            winner = eligible.iloc[0]
            if label == "GBDT" and not g.iloc[0].GBDT:
                winner = g[g.hintset == 0].iloc[0]
            for mode in ["Selector", "Oracle"]:
                if mode == "Oracle" and label == "GBDT":
                    continue
                chosen = (
                    winner
                    if mode == "Selector"
                    else eligible.loc[eligible.sec.idxmin()]
                )
                policy = "Unrestricted" if mode == "Oracle" and key is None else label
                records.append(
                    dict(
                        query=q,
                        fold=chosen.fold,
                        menu="Native",
                        mode=mode,
                        policy=policy,
                        mask=chosen.hintset,
                        allowed=len(eligible),
                        ranked=int(g.proposed.sum()),
                        seconds=chosen.sec,
                        timeout=chosen.timed_out,
                        default_s=b,
                        bare_s=g.iloc[0].sec,
                        oracle_s=g.sec.min(),
                        selector=name,
                        split=split,
                        dop=64,
                    )
                )
    return pd.DataFrame(records)


if __name__ == "__main__":
    df = pd.concat(
        [run(d, m) for d in [1, 16, 64] for m in menus]
        + [
            native(name, split)
            for name in ["HERO", "FASTgres"]
            for split in ["family", "query"]
        ]
    )
    df = df[
        [
            "selector",
            "split",
            "dop",
            "menu",
            "mode",
            "policy",
            "fold",
            "query",
            "mask",
            "allowed",
            "ranked",
            "seconds",
            "default_s",
            "bare_s",
            "oracle_s",
            "timeout",
        ]
    ]
    df.to_csv(OUT / "policy-times.csv", index=False)

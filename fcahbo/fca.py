"""FCA guards mined per (hint set, DOP) block.

Ported from notebooks 06 and 07. Each guard mines one block per hint
set of its DOP over planning-time attributes (see
:mod:`fcahbo.features.fca_attrs`) and turns matching hypotheses into
vetoes. The four methods:

``strict``
    Notebook 06's strict classifier. A positive (regression) intent
    match vetoes, a negative (safe) intent allows, and silence or a
    class conflict abstains.
``strict_lazy``
    The same rules with the Lazy fallback of notebook 06: on abstention,
    intersect the candidate description with each training description
    and block at a 0.5 mean positive share.
``strict_rate``
    The same rules with the Rate fallback: on abstention, block when at
    least half the eligible training queries of the block regressed.
``cost``
    Notebook 07's cost-sensitive guard. Caspailleur enumerates closed
    concepts, then a greedy list of exceptions is fitted on top of the
    cheaper constant action under a cost weighting (``unit``, ``ms``,
    ``sqrt``, ``protect2`` or ``protect4``). Always allows or vetoes.

Mining is deterministic: the attribute vocabulary is sorted by name and
minimal intents are ordered by (size, value).
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import caspailleur as cp
import numpy as np
from bitarray import frozenbitarray

from fcahbo.features.fca_attrs import (
    cross_attrs,
    family,
    hint_attrs,
    load_sql_attributes,
    plan_attrs,
    plan_info,
    plan_tables,
    table_attrs,
)
from fcahbo.guards import guard_training_rows, is_known_safe
from fcahbo.io.plans import load_plan_catalog
from fcahbo.policies import Decision

# Bao's default hint set plus the four primary non-default arms, in the
# notebook's order. Hint set 0 (all operators enabled) needs no guard.
PRIMARY_ARMS = (64, 34, 98, 32)

# Notebook 07's proposed eight-arm order (default + seven non-default
# arms), selected by greedy marginal log-speedup on the training data.
CUSTOM8_ARMS = (64, 34, 98, 32, 53, 48, 18)

COST_WEIGHTS = ("unit", "ms", "sqrt", "protect2", "protect4")


@dataclass(frozen=True)
class _TrainingRow:
    benchmark: str
    query: str
    hintset: int
    regressed: bool
    cost_ms: float
    default_ms: float


@dataclass
class _Block:
    """Fitted hypotheses for one hint set of one DOP."""

    positive: tuple[frozenset[int], ...] = ()
    negative: tuple[frozenset[int], ...] = ()
    # Lazy fallback: training descriptions (kept columns) and labels.
    train: np.ndarray | None = None
    labels: np.ndarray | None = None
    rate: bool = False
    # Cost method: exception intents over the cheaper constant action.
    block_default: bool = False
    rules: tuple[frozenset[int], ...] = ()


def bits(vector) -> int:
    """Pack a boolean vector into its little-endian integer form."""
    return int.from_bytes(
        np.packbits(vector, bitorder="little"), "little"
    )


def pack_rows(matrix: np.ndarray) -> list[int]:
    """One integer description per row of a boolean matrix."""
    return [
        int.from_bytes(row, "little")
        for row in np.packbits(matrix, axis=1, bitorder="little")
    ]


def members(z: int):
    """Yield the set bits of ``z`` from lowest to highest."""
    while z:
        low = z & -z
        yield low.bit_length() - 1
        z ^= low


def reduce_columns(matrix: np.ndarray, qid: np.ndarray) -> list[int]:
    """Column indices worth mining.

    Keeps columns supported by at least three distinct training queries
    (``qid`` groups the rows of one query), that are not constant true,
    and that are not duplicates of an earlier kept column.
    """
    if matrix.shape[1] == 0:
        return []

    any_by_q = np.zeros(
        (int(qid.max()) + 1, matrix.shape[1]), bool
    )
    np.logical_or.at(any_by_q, qid, matrix)
    valid = (any_by_q.sum(axis=0) >= 3) & ~matrix.all(axis=0)

    seen: set[int] = set()
    keep: list[int] = []
    for j in np.flatnonzero(valid):
        key = bits(matrix[:, j])
        if key not in seen:
            keep.append(int(j))
            seen.add(key)
    return keep


def enumerate_extents(matrix: np.ndarray) -> set[int]:
    """All intersections of attribute columns with support >= 3.

    Independent of Caspailleur; used to verify :func:`concept_pool`.
    """
    full = (1 << len(matrix)) - 1
    extents = {full}
    for column in {bits(col) for col in matrix.T}:
        extents.update(
            intersection
            for extent in list(extents)
            if (intersection := extent & column).bit_count() >= 3
        )
    return extents


def minimal_rules(intents) -> tuple[list[int], ...]:
    """Inclusion-minimal intents per class, most specific first."""

    def minimal(patterns):
        keep = []
        for pattern in sorted(
            patterns, key=lambda p: (p.bit_count(), p)
        ):
            if not any((pattern & kept) == kept for kept in keep):
                keep.append(pattern)
        return keep

    return tuple(map(minimal, intents))


def concept_pool(
    train: np.ndarray,
    labels: np.ndarray,
    min_supp: int = 3,
    min_delta: int = 1,
):
    """Mine stable extents with Caspailleur.

    Returns ``(n_extents, rules)`` where every pure rule is a
    ``(label, intent, support, delta)`` tuple. Intent bits index the
    columns of ``train``; a positive extent regresses on all members, a
    negative extent is safe on all members.
    """
    # Both support and delta stability are bounded by the block size.
    if len(labels) < max(min_supp, min_delta):
        return 0, []

    full = (1 << len(labels)) - 1
    pos = bits(labels)
    neg = full ^ pos

    attrs = sorted(
        {bits(column) for column in train.T} - {0, full},
        key=lambda a: (a.bit_count(), a),
    )
    vertical = [
        frozenbitarray(format(attr, f"0{len(labels)}b")[::-1])
        for attr in attrs
    ]
    found = cp.list_stable_extents_via_gsofia(
        vertical,
        n_objects=len(labels),
        min_supp=min_supp,
        min_delta_stability=min_delta,
    )

    descriptions = pack_rows(train)
    rules = []
    for extent in found:
        s = int(extent.to01()[::-1], 2)
        if (s & pos) and (s & neg):
            continue

        indices = members(s)
        intent = descriptions[next(indices)]
        for i in indices:
            intent &= descriptions[i]

        size = s.bit_count()
        delta = min(
            ((s & ~attr).bit_count() for attr in attrs if (s & ~attr)),
            default=size,
        )
        assert delta >= min_delta and size >= min_supp
        rules.append((int(bool(s & pos)), intent, size, delta))

    return len(found), rules


def selected(pool, support: int, delta: int):
    """Minimal pure rules of a concept pool at support and delta."""
    by_class: list[set[int]] = [set(), set()]
    for label, intent, size, stability in pool:
        if size >= support and stability >= delta:
            by_class[label].add(intent)
    return minimal_rules(by_class)


def classify(rules, test: np.ndarray) -> np.ndarray:
    """Strict verdicts: 1 positive, 2 negative, 3 conflict, 0 silence."""
    neg, pos = rules

    def matches(t: int) -> int:
        return int(any(t & rule == rule for rule in pos)) + 2 * int(
            any(t & rule == rule for rule in neg)
        )

    return np.array(
        [matches(t) for t in pack_rows(test)], dtype=np.uint8
    )


def lazy_fca(
    train: np.ndarray, test: np.ndarray, labels: np.ndarray
) -> np.ndarray:
    """Mean positive share over distinct training intersections.

    For each test description, intersect it with every distinct training
    description, average the positive shares of the resulting extents
    with support at least three, and fall back to the training rate when
    none qualifies.
    """
    full = (1 << len(labels)) - 1
    pos = bits(labels)
    vertical = [bits(column) for column in train.T]
    train_rows = set(pack_rows(train))

    cache = {0: full}

    def extent(pattern: int) -> int:
        if pattern not in cache:
            s = full
            for j in members(pattern):
                s &= vertical[j]
            cache[pattern] = s
        return cache[pattern]

    def score(t: int) -> float:
        extents = {extent(t & g) for g in train_rows}
        rates = [
            (s & pos).bit_count() / s.bit_count()
            for s in sorted(extents)
            if s.bit_count() >= 3
        ]
        return sum(rates) / len(rates) if rates else float(labels.mean())

    scores = {t: score(t) for t in set(pack_rows(test))}
    return np.array([scores[t] for t in pack_rows(test)])


def cost_weights(
    regressed: np.ndarray,
    cost_ms: np.ndarray,
    default_ms: np.ndarray,
    weighting: str,
) -> np.ndarray:
    """Signed value of blocking a candidate under a cost objective.

    A regression costs the milliseconds it adds over default; blocking a
    non-regression costs the improvement it forgoes (zero for harmless
    slowdowns up to default). Timed-out rows enter at twice the default.
    """
    avoid = np.where(regressed, cost_ms - default_ms, 0.0)
    forgo = np.maximum(default_ms - cost_ms, 0.0)

    if weighting == "unit":
        return np.where(regressed, 1.0, -1.0)
    if weighting == "ms":
        return avoid - forgo
    if weighting == "sqrt":
        return np.sqrt(avoid) - np.sqrt(forgo)
    if weighting == "protect2":
        return avoid - 2.0 * forgo
    if weighting == "protect4":
        return avoid - 4.0 * forgo
    raise ValueError(f"Unknown weighting: {weighting}")


def cost_candidates(x: np.ndarray, groups: np.ndarray):
    """Closed-concept coverage matrix and its contributing columns.

    Drops constant, rare and duplicate columns on this training block
    only, mines stable extents at support 3 and delta 1, and keeps
    extents covering at least two distinct families.
    """
    attr: dict[int, int] = {}
    for j, column in enumerate(x.T):
        if 3 <= column.sum() < len(x):
            attr.setdefault(bits(column), j)

    keep = [
        attr[value]
        for value in sorted(attr, key=lambda v: (v.bit_count(), v))
    ]
    if not keep:
        return np.zeros((0, len(x)), bool), []

    vertical = [frozenbitarray(x[:, j].tolist()) for j in keep]
    extents = cp.list_stable_extents_via_gsofia(
        vertical,
        n_objects=len(x),
        min_supp=3,
        min_delta_stability=1,
    )
    extents = sorted(
        (e for e in extents if e.count() < len(x)),
        key=lambda e: (-e.count(), e.tobytes()),
    )
    if not extents:
        return np.zeros((0, len(x)), bool), []

    covered = np.array([e.tolist() for e in extents], dtype=bool)
    # Demand at least two independent families per extent.
    ok = np.array([np.ptp(groups[s]) > 0 for s in covered])
    return covered[ok], keep


def cost_fit_list(
    x: np.ndarray,
    groups: np.ndarray,
    covered: np.ndarray,
    keep: list[int],
    weights: np.ndarray,
    limit: int = 8,
) -> dict:
    """Greedy list of exceptions to the cheapest constant prediction.

    ``block_default`` is True when blocking wins on the training block;
    each rule then allows (or blocks, when the default allows). A rule
    must newly cover at least three rows in at least two families and
    reduce the weighted loss.
    """
    block_default = bool(weights.sum() > 0)
    advantage = -weights if block_default else weights
    left = np.ones(len(x), bool)
    rules: list[dict] = []
    # Float matrix used only for fast support and weighted sums.
    z = covered.astype(float)

    while len(rules) < limit and len(z):
        gains = z @ (advantage * left)
        gains[z @ left.astype(float) < 3] = -np.inf

        chosen = -1
        for j in np.argsort(-gains, kind="stable"):
            if gains[j] <= 1e-8:
                break
            active = covered[j] & left
            if np.ptp(groups[active]) == 0:
                continue
            chosen = int(j)
            break
        if chosen < 0:
            break

        intent = [
            int(i)
            for i in np.array(keep)[
                x[covered[chosen]][:, keep].all(axis=0)
            ]
        ]
        assert np.array_equal(x[:, intent].all(axis=1), covered[chosen])
        active = covered[chosen] & left
        rules.append({
            "intent": intent,
            "support": int(covered[chosen].sum()),
            "new_support": int(active.sum()),
            "families": int(len(set(groups[active]))),
            "gain": float(gains[chosen]),
        })
        left[active] = False

    return {"block_default": block_default, "rules": rules}


def cost_decide(model: dict, x: np.ndarray):
    """First-matching-exception verdicts for a cost model.

    Returns ``(blocked, rule_index)`` where ``rule_index`` is -1 when no
    exception matched and the block-level decision applies.
    """
    first = np.full(len(x), -1)
    for r, rule in enumerate(model["rules"]):
        js = rule["intent"]
        if not js:
            continue
        first[(first < 0) & x[:, js].all(axis=1)] = r
    return np.logical_xor(model["block_default"], first >= 0), first


class FcaGuard:
    """Veto hint sets whose planning-time description matches a mined
    regression hypothesis.

    Parameters
    ----------
    runs:
        One :class:`~fcahbo.io.hbo.HboRuns` or a list/tuple of them, one
        per benchmark, all sharing a single DOP. Training rows of every
        instance contribute to the shared blocks, mirroring the
        notebooks' cross-benchmark mining.
    train_queries:
        Union of training queries across the instances. A query must be
        known to at least one instance; each instance trains on its own
        intersection.
    method:
        One of ``"strict"``, ``"strict_lazy"``, ``"strict_rate"`` or
        ``"cost"`` (see the module docstring).
    arms:
        Non-default hint sets to guard. Candidates outside ``arms`` pass
        through with :data:`~fcahbo.policies.Decision.ALLOW`.
    support, delta:
        Minimum query support and delta stability of mined extents.
    regression_cutoff:
        A run is a training regression when it timed out or its
        relative latency exceeds this cutoff, as in notebooks 06/07.
    negative_cutoff:
        Train on regressions plus non-regressions below this relative
        latency, as in notebook 06 (1.0, 1.1 or 1.2).
    weighting:
        Cost objective for ``method="cost"``.
    cost_limit:
        Maximum number of exception rules per cost block.
    root:
        Dataset root holding ``hbo_queries_sql.csv`` and the plan
        catalog.
    """

    METHODS = ("strict", "strict_lazy", "strict_rate", "cost")

    def __init__(
        self,
        runs,
        train_queries: Iterable[str],
        *,
        method: str = "strict_lazy",
        arms: Iterable[int] = PRIMARY_ARMS,
        support: int = 3,
        delta: int = 1,
        regression_cutoff: float = 1.2,
        negative_cutoff: float = 1.2,
        weighting: str = "sqrt",
        cost_limit: int = 8,
        root: str | Path = "datasets/hbo_bench",
    ) -> None:
        instances = (
            tuple(runs) if isinstance(runs, (list, tuple)) else (runs,)
        )
        if not instances:
            raise ValueError(
                "At least one HboRuns instance is required"
            )

        dops = {instance.dop for instance in instances}
        if len(dops) > 1:
            raise ValueError("All runs instances must share one dop")

        benchmarks = [instance.benchmark for instance in instances]
        if len(set(benchmarks)) != len(benchmarks):
            raise ValueError("Duplicate benchmark in runs instances")

        if method not in self.METHODS:
            raise ValueError(f"Unknown method: {method}")
        if weighting not in COST_WEIGHTS:
            raise ValueError(f"Unknown weighting: {weighting}")
        if support < 1 or delta < 1:
            raise ValueError("support and delta must be >= 1")
        if not regression_cutoff > 0:
            raise ValueError("regression_cutoff must be positive")
        if not negative_cutoff > 0:
            raise ValueError("negative_cutoff must be positive")
        if cost_limit < 1:
            raise ValueError("cost_limit must be >= 1")

        arms = tuple(dict.fromkeys(int(a) for a in arms))
        if not arms or any(not 1 <= a <= 127 for a in arms):
            raise ValueError(
                "arms must be non-empty hint sets in [1, 127]"
            )

        queries = tuple(train_queries)
        if not queries:
            raise ValueError("Training query list is empty")
        if len(set(queries)) != len(queries):
            raise ValueError(
                "Training query list contains duplicates"
            )

        owner: dict[str, str] = {}
        for benchmark, instance in zip(benchmarks, instances):
            for query in instance.queries:
                if query in owner and owner[query] != benchmark:
                    raise ValueError(
                        f"Query {query!r} appears in multiple benchmarks"
                    )
                owner[query] = benchmark

        unknown = set(queries) - set(owner)
        if unknown:
            raise ValueError(
                f"Unknown training queries: {sorted(unknown)}"
            )

        self._instances = dict(zip(benchmarks, instances))
        self._owner = owner
        self._dop = instances[0].dop
        self._method = method
        self._arms = arms
        self._support = support
        self._delta = delta
        self._regression_cutoff = regression_cutoff
        self._negative_cutoff = negative_cutoff
        self._weighting = weighting
        self._cost_limit = cost_limit
        self.train_queries = frozenset(queries)

        self._attr_cache: dict[tuple[str, int], frozenset[str]] = {}
        self._prepare_contexts(root)
        self._fit()

    # -- training-time preparation -------------------------------------

    def _prepare_contexts(self, root: str | Path) -> None:
        """Per-query base attributes and default-plan summaries."""
        sql_attributes = load_sql_attributes(root)

        self._query_attrs: dict[str, frozenset[str]] = {}
        self._plan_infos: dict[str, dict] = {}

        for benchmark, instance in self._instances.items():
            catalog = load_plan_catalog(instance, root)
            frame = instance.frame
            if "is_default" in frame.columns:
                defaults = frame.loc[frame["is_default"].astype(bool)]
            else:
                defaults = frame.loc[frame["hintset"] == 0]

            for query, plan_id in zip(
                defaults["query"], defaults["plan_id"]
            ):
                try:
                    plan = catalog[(query, plan_id)]
                except KeyError as error:
                    raise KeyError(
                        f"Missing default EXPLAIN plan for "
                        f"{benchmark} query {query!r}"
                    ) from error

                info = plan_info(plan)
                self._plan_infos[query] = info

                key = (benchmark, query)
                if key in sql_attributes:
                    base = sql_attributes[key]
                elif benchmark == "TPCH":
                    # No SQL in the TPC-H release; the plan's table set
                    # stands in for the FROM list.
                    base = table_attrs(plan_tables(plan))
                else:
                    raise KeyError(f"Missing SQL for {key}")

                self._query_attrs[query] = base | plan_attrs(info)

    def _attributes(self, query: str, hintset: int) -> frozenset[str]:
        key = (query, hintset)
        cached = self._attr_cache.get(key)
        if cached is None:
            cached = (
                self._query_attrs[query]
                | hint_attrs(hintset)
                | cross_attrs(self._plan_infos[query], hintset)
            )
            self._attr_cache[key] = cached
        return cached

    def _collect_training_rows(self) -> list[_TrainingRow]:
        """Eligible changed-plan rows of the training queries, per arm."""
        records: list[_TrainingRow] = []

        for benchmark, instance in self._instances.items():
            target = [
                query for query in self.train_queries
                if self._owner.get(query) == benchmark
            ]
            if not target:
                continue

            frame = instance.frame.loc[
                instance.frame["query"].isin(set(target))
            ]
            frame = guard_training_rows(frame)
            frame = frame.loc[frame["hintset"].isin(self._arms)]

            regressed = (
                frame["timed_out"].astype(bool)
                | (frame["rel_latency"] > self._regression_cutoff)
            )
            eligible = (
                regressed
                | (frame["rel_latency"] < self._negative_cutoff)
            )
            frame = frame.loc[eligible].assign(regressed=regressed)

            if frame["default_ms"].isna().any():
                raise ValueError(
                    f"Missing workload default time in {benchmark} "
                    "training"
                )

            for row in frame.itertuples(index=False):
                # effective_ms already charges timed-out runs at twice
                # the same-dop default, the notebooks' timeout proxy.
                records.append(_TrainingRow(
                    benchmark=benchmark,
                    query=row.query,
                    hintset=int(row.hintset),
                    regressed=bool(row.regressed),
                    cost_ms=float(row.effective_ms),
                    default_ms=float(row.default_ms),
                ))

        if not records:
            raise ValueError(
                "No eligible training rows for the given queries and arms"
            )
        return records

    def _fit(self) -> None:
        records = self._collect_training_rows()

        attributes = [
            self._attributes(record.query, record.hintset)
            for record in records
        ]
        vocabulary = sorted({a for attrs in attributes for a in attrs})
        index = {name: i for i, name in enumerate(vocabulary)}

        self._vocabulary = vocabulary
        self._index = index

        matrix = np.zeros((len(records), len(vocabulary)), bool)
        for i, attrs in enumerate(attributes):
            for name in attrs:
                matrix[i, index[name]] = True

        # One identifier per (benchmark, query): a query may have a row
        # per arm, but counts its attribute support only once.
        query_keys = sorted(
            {(r.benchmark, r.query) for r in records}
        )
        query_code = {key: i for i, key in enumerate(query_keys)}
        qid = np.array(
            [query_code[(r.benchmark, r.query)] for r in records],
            dtype=int,
        )

        families = sorted(
            {family(r.benchmark, r.query) for r in records}
        )
        family_code = {name: i for i, name in enumerate(families)}
        groups = np.array(
            [family_code[family(r.benchmark, r.query)] for r in records],
            dtype=int,
        )

        labels = np.array([r.regressed for r in records], dtype=bool)
        weights = cost_weights(
            labels,
            np.array([r.cost_ms for r in records]),
            np.array([r.default_ms for r in records]),
            self._weighting,
        )

        keep = reduce_columns(matrix, qid)
        self._keep = np.array(keep, dtype=int)
        self._keep_pos = {
            name: pos
            for pos, name in enumerate(
                vocabulary[j] for j in keep
            )
        }

        arm_indices = np.array(
            [r.hintset for r in records], dtype=int
        )
        blocks: dict[int, _Block] = {}

        for arm in self._arms:
            a = np.flatnonzero(arm_indices == arm)
            if a.size == 0:
                blocks[arm] = _Block()
                continue

            y = labels[a]
            if self._method == "cost":
                covered, ckeep = cost_candidates(matrix[a], groups[a])
                model = cost_fit_list(
                    matrix[a],
                    groups[a],
                    covered,
                    ckeep,
                    weights[a],
                    limit=self._cost_limit,
                )
                blocks[arm] = _Block(
                    block_default=model["block_default"],
                    rules=tuple(
                        frozenset(rule["intent"])
                        for rule in model["rules"]
                    ),
                )
            else:
                xt = matrix[a][:, self._keep]
                if xt.shape[1]:
                    _, pool = concept_pool(
                        xt, y, self._support, self._delta
                    )
                    neg, pos = selected(
                        pool, self._support, self._delta
                    )
                else:
                    neg, pos = [], []
                # Intent bits index the kept columns; decisions compare
                # against vocabulary indices.
                to_vocab = lambda patterns: tuple(
                    frozenset(int(self._keep[j]) for j in members(p))
                    for p in patterns
                )
                blocks[arm] = _Block(
                    positive=to_vocab(pos),
                    negative=to_vocab(neg),
                    train=xt,
                    labels=y,
                    rate=bool(y.mean() >= 0.5),
                )

        self._blocks = blocks

    # -- decisions -------------------------------------------------------

    def decide(self, query: str, candidate) -> Decision:
        """Verdict on one candidate of one query.

        The default hint set and unchanged plans are always safe; hint
        sets outside the guarded arms pass through.
        """
        hintset, dop = candidate

        if dop != self._dop:
            raise ValueError(
                "Candidate dop does not match the guard"
            )

        benchmark = self._owner.get(query)
        if benchmark is None:
            raise KeyError(f"Unknown query: {query!r}")

        if is_known_safe(self._instances[benchmark].get(query, hintset)):
            return Decision.ALLOW

        block = self._blocks.get(hintset)
        if block is None:
            # Hint set outside the guarded arms: nothing was learned.
            return Decision.ALLOW

        present = frozenset(
            self._index[name]
            for name in self._attributes(query, hintset)
            if name in self._index
        )

        if self._method == "cost":
            matched = any(intent <= present for intent in block.rules)
            blocked = block.block_default != matched
            return Decision.VETO if blocked else Decision.ALLOW

        positive = any(rule <= present for rule in block.positive)
        negative = any(rule <= present for rule in block.negative)

        if positive != negative:
            return Decision.VETO if positive else Decision.ALLOW

        # Silence or a class conflict: apply the fallback.
        if self._method == "strict":
            return Decision.ABSTAIN

        if (
            block.train is None
            or block.labels is None
            or not len(block.labels)
        ):
            return Decision.ABSTAIN

        if self._method == "strict_rate":
            return Decision.VETO if block.rate else Decision.ALLOW

        score = lazy_fca(
            block.train,
            self._test_vector(present),
            block.labels,
        )[0]
        if np.isnan(score):
            return Decision.ABSTAIN
        return Decision.VETO if score >= 0.5 else Decision.ALLOW

    def _test_vector(self, present: frozenset[int]) -> np.ndarray:
        """One training-shaped boolean row for a candidate description."""
        vector = np.zeros((1, len(self._keep)), bool)
        for name, pos in self._keep_pos.items():
            if self._index[name] in present:
                vector[0, pos] = True
        return vector

    def __repr__(self) -> str:
        return (
            f"FcaGuard(method={self._method!r}, arms={self._arms}, "
            f"dop={self._dop}, queries={len(self.train_queries)})"
        )
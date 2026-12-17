"""Eraser (Weng et al., PVLDB 17(5), 2024) as an offline GuardRail.

Runs Eraser's own code from a clone of duoyw/Eraser (c89b3f2), imported at run
time (``FCAHBO_ERASER_ROOT``, default ``datasets/lqo_data/raw/Eraser``):

- plans: ``RegressionFramework.Plan.PgPlan`` (via the framework's constructor),
  after qualifying openGauss scan filters with their alias, writing
  constant-first comparisons column first, and removing openGauss's
  ", (LLVM Optimized)" suffix (``qualify_plan``), so that Eraser's parser
  reads column, operator and value as it does for PostgreSQL EXPLAIN VERBOSE;
- per-plan training metric: ``lero_test.LeroTest._add_plan_metric``;
- stage 2 (segment model): ``LeroRegressionFramework.build`` -> five
  ``AdaptivePlanGroup`` trees, and ``LeroRegressionFramework.evaluate`` for the
  pairwise confidence of "model prefers plan A over plan B";
- stage 1 filter: ``StatisticTrainJob`` + ``StatisticTest.is_shifted`` (unseen
  structure / join keys / tables / filter columns), built from training plans
  and SQL text only;
- plan choice: the loop of ``lero_test.select_plan_by_lero_model_regression``
  (pairwise wins with confidence >= beta; most wins, ties by lowest prediction;
  the default plan if it wins at least as often), with
  ``LeroTest._get_idx_min_predict_latency_with_max_count`` for ties.

What cannot run offline is stage 1's *accuracy measurement*: Eraser executes
generated "shifted" SQL (``EXPLAIN ANALYZE`` on a live PostgreSQL) to decide, per
category (structure, join, table, filter), whether the model is accurate enough
on unseen values (accuracy >= 0.6). Those four switches are a parameter here:

  stage1="none"      no unseen-feature filtering (Eraser's own "disable_unseen" ablation)
  stage1="all"       filter every unseen category (as if the model failed all four)
  stage1={...}       measured accuracies {"structure", "join", "table", "filter"}

hbo_bench is openGauss on the HERO authors' hardware, so the measured variant
would need shifted SQL run on that setup; it is left as a parameter.

As a GuardRail: Eraser chooses one plan per query among the selector's scored
candidates; ``decide`` allows exactly that candidate. With
``GuardedPolicy(selector, eraser, on_veto="next")`` the final choice is Eraser's
choice (faithful). With ``on_veto="default"`` Eraser can only confirm the
selector's top-1 (a veto-only variant).

Eraser needs a latency-like score for every candidate *including the default*,
so it wraps selectors such as Bao or GBDT, not HERO.

Training uses the selector's predictions on its own training queries, as Eraser
does with Lero's model. Imports stub ``Hyperqo.plan2latency`` and
``Perfguard.plan2score`` (they connect to the authors' database at import time
and are only used for the HyperQO / PerfGuard variants); the torch default dtype,
which Eraser's Lero module switches to float64 at import, is restored.
"""

from __future__ import annotations

import math
import os
import re
import sys
import types
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from fcahbo.policies import Candidate, CandidateContext, Decision, ranked_with_context
from fcahbo.workload import Unsupported, check_queries


DEFAULT_ERASER_ROOT = "datasets/lqo_data/raw/Eraser"
STAGE1_KEYS = ("structure", "join", "table", "filter")
BETA_IMDB_LERO = 0.9  # RegressionFramework.utils.get_beta_params("lero", "imdb")

_MODULES: dict = {}


class IncompatibleSelector(Unsupported):
    """The selector does not give Eraser a score for every candidate."""


def eraser_root(path: str | Path | None = None) -> Path:
    root = Path(path or os.environ.get("FCAHBO_ERASER_ROOT", DEFAULT_ERASER_ROOT))
    if not (root / "RegressionFramework" / "RegressionFramework.py").exists():
        raise FileNotFoundError(f"Eraser clone not found at {root}; set FCAHBO_ERASER_ROOT")
    return root.resolve()


def _stub(name: str, function: str) -> None:
    if name in sys.modules:
        return

    def unavailable(*_args, **_kwargs):
        raise RuntimeError(f"{name}.{function} is stubbed in the offline Eraser port")

    module = types.ModuleType(name)
    setattr(module, function, unavailable)
    sys.modules[name] = module


def _load(root: Path) -> SimpleNamespace:
    if root in _MODULES:
        return _MODULES[root]

    import torch

    dtype = torch.get_default_dtype()
    paths = [str(root), str(root / "test_script"), str(root / "Hyperqo"), str(root / "Perfguard")]
    for path in reversed(paths):
        if path not in sys.path:
            sys.path.insert(0, path)

    _stub("Hyperqo.plan2latency", "get_hyperqo_result")
    _stub("Perfguard.plan2score", "get_perfguard_result")

    try:
        import RegressionFramework.RegressionFramework as framework
        import lero_test
        from RegressionFramework.NonShiftedModel.AdaptivaGroupTree import TreeNode
        from RegressionFramework.Plan.PlanFactory import PlanFactory
        from RegressionFramework.ShiftedPlanProducer.statistic import (
            StatisticTest,
            StatisticTrainJob,
        )
        from RegressionFramework.StaticPlanGroup import Group
    finally:
        torch.set_default_dtype(dtype)

    modules = SimpleNamespace(
        framework=framework,
        LeroTest=lero_test.LeroTest,
        PlanFactory=PlanFactory,
        StatisticTrainJob=StatisticTrainJob,
        StatisticTest=StatisticTest,
        Group=Group,
        TreeNode=TreeNode,
    )
    _MODULES[root] = modules
    return modules


def _train_statistics(modules):
    """StatisticTrainJob that skips queries without SELECT columns (COUNT(*)).

    Its ``_extract_project_cols`` indexes ``columns_dict["select"]``, which a
    ``SELECT COUNT(*)`` query (27 SQ queries) lacks; Eraser already skips SQL it
    cannot parse in the same function. Projection columns only feed shifted-SQL
    generation for the live-database stage-1 measurement, not used offline.
    """
    from sql_metadata import Parser

    base = modules.StatisticTrainJob

    def has_select_columns(sql):
        try:
            return "select" in Parser(sql).columns_dict
        except Exception:
            return True  # let Eraser's own handling decide

    class TrainStatistics(base):
        def _extract_project_cols(self, sqls):
            return super()._extract_project_cols([q for q in sqls if has_select_columns(q)])

    return TrainStatistics


class _OfflineShiftedManager:
    """Stage 1 without the live database: fixed delete switches, real unseen test."""

    def __init__(self, modules, flags: tuple[bool, bool, bool, bool]):
        self._modules = modules
        self.flags = flags
        self.statistic_test = None

    def build(self, plans, sqls):
        train = _train_statistics(self._modules)("fcahbo_offline", "imdb")
        train.cache.enable = False  # never read or write Eraser's on-disk caches
        train.build(plans, sqls)
        self.statistic_test = self._modules.StatisticTest(train, *self.flags)

    def get_subspace_result(self, confidence=None):
        return self.flags

    def is_filter(self, plan):
        return self.statistic_test.is_shifted(plan)


def _stage1_flags(stage1) -> tuple[bool, bool, bool, bool]:
    """(structure, join, table, filter) delete switches, as in ShiftedManager.build."""
    if stage1 == "none":
        return (False, False, False, False)
    if stage1 == "all":
        return (True, True, True, True)
    if isinstance(stage1, dict):
        missing = set(STAGE1_KEYS) - set(stage1)
        if missing:
            raise ValueError(f"stage1 accuracies miss {sorted(missing)}")
        # shifted_space_thres = 0.6; ShiftedManager maps a non-positive table
        # accuracy to 0.5 before comparing.
        table = stage1["table"] if stage1["table"] > 0 else 0.5
        accuracies = (stage1["structure"], stage1["join"], table, stage1["filter"])
        return tuple(a < 0.6 for a in accuracies)
    raise ValueError("stage1 must be 'none', 'all' or a dict of accuracies")


class EraserGuard:
    """Eraser's plan choice among a selector's scored candidates, as a guard rail."""

    def __init__(
        self,
        workload,
        train_queries: Iterable[str],
        selector,
        beta: float = BETA_IMDB_LERO,
        stage1="none",
        sql: dict[str, str] | None = None,
        root: str | Path | None = None,
        leaf_min_count: int = 5,
    ) -> None:
        queries = check_queries(workload, train_queries, "Training")
        self.workload = workload
        self.selector = selector
        self.beta = float(beta)
        self.flags = _stage1_flags(stage1)
        self.stage1 = stage1 if isinstance(stage1, str) else "measured"
        self.modules = modules = _load(eraser_root(root))

        if sql is None:
            sql = _load_sql(workload)
        missing = [q for q in queries if q not in sql]
        if missing:
            raise Unsupported(f"Eraser needs SQL text; missing for {missing[:5]}")

        self._sql = sql
        self._columns: dict[str, dict[str, set[str]]] = {}

        self._lero = SimpleNamespace(
            predict=lambda _model, plans: [p["predict"] for p in plans],
        )

        self.unparsable_plans_ = 0
        plans_for_queries = [p for p in (self._plans(q)[1] for q in queries) if p]
        modules.LeroTest._add_plan_metric(self._lero, plans_for_queries, None, None)

        framework_cls = modules.framework.LeroRegressionFramework
        framework = framework_cls.__new__(framework_cls)
        modules.framework.RegressionFramework.__init__(
            framework,
            plans=None,
            sqls=[sql[q] for q in queries],
            db="imdb",
            training_set_name="fcahbo_offline",
            model=None,
            algo="lero",
            mode="static",
            leaf_ele_min_count=leaf_min_count,
            forest=100,
            plans_for_queries=plans_for_queries,
        )
        framework.plans_2_predicts = {}
        framework.shifted_manager = _OfflineShiftedManager(modules, self.flags)
        framework.config_dict = None
        framework.subspace_confidence = {}
        framework.build()

        # Only Eraser's memory-cleanup helper reads these registries.
        modules.Group.all_groups.clear()
        modules.TreeNode.tree_nodes.clear()

        self.framework = framework
        self._choices: dict[str, Candidate] = {}

    # --------------------------------------------------------------- plans

    def _plans(self, query: str) -> tuple[list[Candidate], list[dict]]:
        """Default first, then the selector's candidates; one entry per distinct plan."""
        default = self.workload.default_candidate(query)
        scored = {c: ctx for c, ctx in ranked_with_context(self.selector, query)}

        if default not in scored or scored[default].score is None:
            raise IncompatibleSelector(
                "Eraser needs the selector to score every candidate, including "
                f"the default {default} (query {query!r})"
            )

        order = [default] + [c for c in scored if c != default]
        candidates, plans, seen = [], [], set()
        for candidate in order:
            score = scored[candidate].score
            row = self.workload.row(query, candidate)
            key = (row.get("dop"), row["plan_id"])
            if key in seen or (candidate != default and score == float("inf")):
                continue
            seen.add(key)
            plan = {
                "Plan": qualify_plan(self.workload.plan(query, candidate), self._alias_columns(query)),
                "Execution Time": float(row["effective_ms"]),
                "predict": float(score),
            }
            if not self._parsable(plan):
                # Eraser's PgPlan cannot parse some predicates (e.g. SQ's regex
                # matches); such plans can be neither learned from nor chosen.
                self.unparsable_plans_ += 1
                if candidate == default:
                    return [default], []
                continue
            candidates.append(candidate)
            plans.append(plan)
        return candidates, plans

    def _parsable(self, plan: dict) -> bool:
        try:
            self.modules.PlanFactory.get_plan_instance("pg", plan)
        except Exception:  # Eraser raises RuntimeError / IndexError / AssertionError
            return False
        return True

    def _alias_columns(self, query: str) -> dict[str, set[str]]:
        if query not in self._columns:
            if query not in self._sql:
                raise Unsupported(f"Eraser needs SQL text for {query!r}")
            self._columns[query] = alias_columns(self._sql[query])
        return self._columns[query]

    # -------------------------------------------------------------- choice

    def choice(self, query: str) -> Candidate:
        """Eraser's plan for the query (the default candidate when it falls back)."""
        if query in self._choices:
            return self._choices[query]

        candidates, plans = self._plans(query)
        if not plans:  # the default plan itself is not parsable: Eraser falls back
            self._choices[query] = candidates[0]
            return candidates[0]
        predicts = [p["predict"] for p in plans]
        if not math.isfinite(predicts[0]):
            # The selector cannot score the default plan (Bao: unfeaturizable
            # plan), so no pairwise comparison with it exists; Eraser falls back.
            self._choices[query] = candidates[0]
            return candidates[0]
        make = self.modules.PlanFactory.get_plan_instance
        objects = [make("pg", p) for p in plans]

        # lero_test.select_plan_by_lero_model_regression, one query.
        id_to_win_count = {}
        for j in range(len(plans)):
            win_count = 0
            for k in range(len(plans)):
                if j == k:
                    continue
                if predicts[j] < predicts[k]:
                    confidence = self.framework.evaluate(objects[j], objects[k])
                    if confidence >= self.beta:
                        win_count += 1
            id_to_win_count[j] = win_count

        db_win_count = id_to_win_count[0]
        id_win_count = sorted(id_to_win_count.items(), key=lambda x: x[1])
        choose = self.modules.LeroTest._get_idx_min_predict_latency_with_max_count(
            self._lero, id_win_count, predicts
        )
        choose = 0 if db_win_count >= id_to_win_count[choose] else choose

        self._choices[query] = candidates[choose]
        return candidates[choose]

    def decide(
        self,
        query: str,
        candidate: Candidate,
        context: CandidateContext | None = None,
    ) -> Decision:
        return Decision.ALLOW if candidate == self.choice(query) else Decision.VETO


_QUALIFIED = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\b")


def alias_columns(sql: str) -> dict[str, set[str]]:
    """alias -> columns the SQL references as alias.column (lower case)."""
    columns: dict[str, set[str]] = {}
    for alias, column in _QUALIFIED.findall(_strip_literals(sql)):
        columns.setdefault(alias.lower(), set()).add(column.lower())
    return columns


def _strip_literals(text: str) -> str:
    return re.sub(r"'(?:[^']|'')*'", "''", text)


def qualify_filter(condition: str, alias: str, columns: set[str]) -> str:
    """Prefix bare references to the alias's columns, outside string literals.

    openGauss EXPLAIN prints scan filters as ``((info)::text = 'x'::text)``;
    PostgreSQL EXPLAIN VERBOSE, which Eraser's parser expects, prints
    ``((it.info)::text = 'x'::text)``.
    """
    if not columns:
        return condition
    pattern = re.compile(
        r"(?<![\w.])(" + "|".join(sorted(map(re.escape, columns), key=len, reverse=True)) + r")(?![\w.(])"
    )
    parts = re.split(r"('(?:[^']|'')*')", condition)
    for i in range(0, len(parts), 2):  # even parts are outside literals
        parts[i] = pattern.sub(lambda m: f"{alias}.{m.group(1)}", parts[i])
    return "".join(parts)


# openGauss appends this to a condition it JIT-compiles; it is not part of the
# predicate, and Eraser's parser would read it into the literal value.
_OPENGAUSS_ANNOTATIONS = re.compile(r"(?:,\s*\(LLVM Optimized\))+\s*$")


def strip_annotations(condition: str) -> str:
    return _OPENGAUSS_ANNOTATIONS.sub("", condition)


_FLIP = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "=": "=", "<>": "<>"}
_CONSTANT_FIRST = re.compile(
    r"\(\s*(-?\d+(?:\.\d+)?)\s*(<=|>=|<>|<|>|=)\s*([A-Za-z_]\w*\.[A-Za-z_]\w*)\s*\)"
)


def commute_constants(condition: str) -> str:
    """(1990 < t.year) -> (t.year > 1990): Eraser's parser expects column first.

    openGauss keeps the operand order of the SQL (SQ writes ranges this way);
    only numeric constants compared with a qualified column are rewritten.
    """
    parts = re.split(r"('(?:[^']|'')*')", condition)
    for i in range(0, len(parts), 2):
        parts[i] = _CONSTANT_FIRST.sub(
            lambda m: f"({m.group(3)} {_FLIP[m.group(2)]} {m.group(1)})", parts[i]
        )
    return "".join(parts)


def qualify_plan(node: dict, columns: dict[str, set[str]]) -> dict:
    """Copy of a plan tree in the form Eraser parses (PostgreSQL EXPLAIN VERBOSE).

    Scan filters are qualified by the scan's alias and written column first,
    and openGauss's ", (LLVM Optimized)" suffix is removed from every condition.
    """
    node = dict(node)
    for key in ("Filter", "Join Filter", "Hash Cond", "Merge Cond", "Index Cond", "Recheck Cond"):
        if isinstance(node.get(key), str):
            node[key] = strip_annotations(node[key])
    alias = node.get("Alias")
    if alias and "Filter" in node:
        node["Filter"] = commute_constants(
            qualify_filter(node["Filter"], alias, columns.get(alias.lower(), set()))
        )
    if "Plans" in node:
        node["Plans"] = [qualify_plan(child, columns) for child in node["Plans"]]
    return node


def _load_sql(workload) -> dict[str, str]:
    path = Path(getattr(workload, "root", "datasets/hbo_bench")) / "hbo_queries_sql.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run datasets/scripts/hbo_sql.py")
    frame = pd.read_csv(path)
    return dict(zip(frame["query"], frame["sql"]))

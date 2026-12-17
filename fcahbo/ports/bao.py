"""Bao (Marcus et al., SIGMOD 2021) as an offline Selector.

The model is Bao's own code from the pinned BaoForPostgreSQL commit (1c15600):
``bao_server/model.py`` (BaoRegression: log + min-max target transform, TCNN,
Adam, 100 epochs with Bao's stopping rule) and ``featurize.py`` (TreeFeaturizer).
It is imported at run time from a clone, not copied, because Bao is AGPL-3.0.
The clone is made by ``datasets/scripts/reproduce.sh`` (``lqo_data/raw/``); point
``bao_root`` or ``FCAHBO_BAO_ROOT`` at another one if needed.

Arms are read from ``pg_extension/bao_planner.h`` (``set_arm_options``). Each arm
enables a subset of six PostgreSQL switches and never touches bitmap scans, so
it is exactly one hbo_bench hint set. Arm 0 enables everything (= default).

Offline setting (differs from the online system, by design of this project):

- Experience = every distinct plan of the training queries under the chosen
  arms, with its recorded runtime (timeouts at their lower bound). Online Bao
  only sees plans it executed.
- No buffer-cache features (``have_cache_data=False``): hbo_bench does not record
  buffer state. The released server uses them.
- No Thompson sampling: the released code has none; it retrains periodically
  and takes the arm with the lowest predicted latency, as here.
- With several dops loaded, every arm is ranked at every dop; the plan JSON is
  the only input, as in Bao.

Plan normalization (openGauss plans that Bao's TreeBuilder rejects):
InitPlan/SubPlan children are dropped, BitmapAnd/BitmapOr pass through their
first member. Plans that still fail are excluded from training and ranked last
with score +inf: 6 JOB plans with an empty ``Result`` leaf, and bitmap index
scans whose index name contains no relation of the training plans (Bao's
TreeBuilder rule; happens on SQ when a relation is absent from training).
"""

from __future__ import annotations

import copy
import importlib
import os
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from fcahbo.policies import Candidate, CandidateContext
from fcahbo.workload import check_queries


DEFAULT_BAO_ROOT = "datasets/lqo_data/raw/BaoForPostgreSQL"

# Bao switch name -> hbo_bench bit (7-bit mask, bit set = operator disabled,
# highest bit = nested loop; see hbo_tidy.py).
_HBO_BIT = {
    "enable_nestloop": 6,
    "enable_mergejoin": 5,
    "enable_hashjoin": 4,
    # bit 3 = bitmap scan: Bao never disables it
    "enable_indexonlyscan": 2,
    "enable_indexscan": 1,
    "enable_seqscan": 0,
}

SUBPLAN_RELATIONSHIPS = {"InitPlan", "SubPlan", "exec_init_plan", "exec_sub_plan"}
BITMAP_SET_OPERATORS = {"BitmapAnd", "BitmapOr"}

ARM_SETS = {
    "bao5": 5,     # bao_num_arms default in pg_extension/bao_configs.h
    "bao26": 26,   # BAO_MAX_ARMS: every arm defined in bao_planner.h
}


def bao_root(path: str | Path | None = None) -> Path:
    root = Path(path or os.environ.get("FCAHBO_BAO_ROOT", DEFAULT_BAO_ROOT))
    if not (root / "bao_server" / "model.py").exists():
        raise FileNotFoundError(
            f"BaoForPostgreSQL clone not found at {root}. Run "
            "datasets/scripts/reproduce.sh or set FCAHBO_BAO_ROOT."
        )
    return root


def parse_arms(header: str | Path) -> list[int]:
    """hbo_bench hint set of every Bao arm, in arm order, from bao_planner.h."""
    text = Path(header).read_text()
    body = text[text.index("static void set_arm_options"):]
    body = body[: body.index("default:")]

    arms: dict[int, int] = {}
    for match in re.finditer(r"case\s+(\d+)\s*:(.*?)break;", body, re.S):
        enabled = set(re.findall(r"(enable_\w+)\s*=\s*true", match.group(2)))
        unknown = enabled - set(_HBO_BIT)
        if unknown:
            raise ValueError(f"Arm {match.group(1)} sets unknown switches {unknown}")
        disabled = set(_HBO_BIT) - enabled
        arms[int(match.group(1))] = sum(1 << _HBO_BIT[s] for s in disabled)

    if sorted(arms) != list(range(len(arms))):
        raise ValueError("Arms in bao_planner.h are not numbered 0..n-1")
    if arms[0] != 0:
        raise ValueError("Arm 0 must enable every switch")

    return [arms[i] for i in range(len(arms))]


def normalize_plan(node: dict[str, Any]) -> dict[str, Any]:
    """Copy of an EXPLAIN node tree in the shape Bao's TreeBuilder accepts."""
    node = dict(node)
    children = [
        child
        for child in node.get("Plans", [])
        if child.get("Parent Relationship") not in SUBPLAN_RELATIONSHIPS
    ]

    if node.get("Node Type") in BITMAP_SET_OPERATORS and children:
        children = children[:1]

    if children:
        node["Plans"] = [normalize_plan(child) for child in children]
    else:
        node.pop("Plans", None)

    return node


def _relations(plans: list[dict]) -> list[str]:
    """featurize.get_all_relations, longest first as TreeBuilder keeps them."""
    names = set()

    def walk(node):
        if "Relation Name" in node:
            names.add(node["Relation Name"])
        for child in node.get("Plans", []):
            walk(child)

    for plan in plans:
        walk(plan["Plan"])
    return sorted(names, key=len, reverse=True)


class _BaoModules:
    """Bao's server modules, imported once without leaking generic module names."""

    _loaded: dict[Path, tuple[Any, Any]] = {}

    @classmethod
    def load(cls, root: Path) -> tuple[Any, Any]:
        root = root.resolve()
        if root not in cls._loaded:
            server = str(root / "bao_server")
            generic = ("model", "net", "featurize")
            saved = {name: sys.modules.pop(name) for name in generic if name in sys.modules}
            sys.path.insert(0, server)
            try:
                model = importlib.import_module("model")
                featurize = importlib.import_module("featurize")
            finally:
                sys.path.remove(server)
                for name in generic:
                    sys.modules.pop(name, None)
                sys.modules.update(saved)
            cls._loaded[root] = (model, featurize)
        return cls._loaded[root]


class BaoSelector:
    """Rank arm candidates by Bao's predicted latency (lower first)."""

    SCORE_KIND = "predicted_ms"

    def __init__(
        self,
        workload,
        train_queries: Iterable[str],
        arms: str | Iterable[int] = "bao5",
        seed: int = 0,
        root: str | Path | None = None,
        verbose: bool = False,
    ) -> None:
        import torch

        queries = check_queries(workload, train_queries, "Training")
        self.workload = workload
        self.train_queries = frozenset(queries)
        self.root = bao_root(root)
        self.seed = seed

        model_module, featurize = _BaoModules.load(self.root)
        self._featurize = featurize

        all_arms = parse_arms(self.root / "pg_extension" / "bao_planner.h")
        if isinstance(arms, str):
            if arms == "all":
                self.hintsets = tuple(range(128))
            elif arms in ARM_SETS:
                self.hintsets = tuple(all_arms[: ARM_SETS[arms]])
            else:
                raise ValueError(f"Unknown arm set {arms!r}; use {sorted(ARM_SETS)} or 'all'")
            self.arm_set = arms
        else:
            self.hintsets = tuple(dict.fromkeys(int(h) for h in arms))
            self.arm_set = "custom"

        if len(set(self.hintsets)) != len(self.hintsets):
            raise ValueError("Duplicate hint sets in the arm set")

        frame = workload.frame
        self._arm_rows = frame.loc[frame["hintset"].isin(self.hintsets)]

        train = self._arm_rows.loc[self._arm_rows["query"].isin(queries)]
        train = train.drop_duplicates(["query", "dop", "plan_id"])

        # Relations Bao knows = "Relation Name" values of its training plans
        # (featurize.get_all_relations); None while they are being collected.
        self._relations: list[str] | None = None
        self.unscorable_plans_ = 0

        candidates = []
        for query, candidate, target in zip(
            train["query"], train["candidate"], train["effective_ms"]
        ):
            plan = self._bao_plan(query, candidate)
            if plan is not None:
                candidates.append((plan, float(target)))

        # A bitmap index scan is readable only if its index name contains a
        # known relation, and the relations come from the kept plans: filter
        # until nothing changes (Bao's fit would raise TreeBuilderError).
        while True:
            self._relations = _relations([plan for plan, _ in candidates])
            kept = [(p, t) for p, t in candidates if self._tree_ok(p["Plan"])]
            if len(kept) == len(candidates):
                break
            candidates = kept

        plans = [plan for plan, _ in candidates]
        targets = [target for _, target in candidates]
        self.skipped_training_plans_ = len(train) - len(plans)

        if len(plans) < 2:
            raise ValueError("Bao needs at least two featurizable training plans")

        torch.manual_seed(seed)
        np.random.seed(seed)
        self.model = model_module.BaoRegression(verbose=verbose, have_cache_data=False)
        self.model.fit(plans, np.asarray(targets))
        self.training_plans_ = len(plans)

        self._cache: dict[str, list[tuple[Candidate, CandidateContext]]] = {}
        self._featurizable: dict[tuple[str, Any], bool] = {}

    # ------------------------------------------------------------------ plans

    def _bao_plan(self, query: str, candidate) -> dict | None:
        """{"Plan": normalized tree}, or None if Bao cannot featurize it."""
        plan = {"Plan": normalize_plan(copy.deepcopy(self.workload.plan(query, candidate)))}
        if not self._tree_ok(plan["Plan"]):
            return None
        return plan

    def _tree_ok(self, node: dict) -> bool:
        """Whether Bao's TreeBuilder.plan_to_feature_tree accepts the tree."""
        f = self._featurize
        children = node.get("Plans", [])
        if len(children) == 1:
            return self._tree_ok(children[0])
        if f.is_join(node):
            return len(children) == 2 and all(self._tree_ok(c) for c in children)
        if f.is_scan(node):
            return not children and self._relation_ok(node)
        return False

    def _relation_ok(self, node: dict) -> bool:
        """TreeBuilder.__relation_name would find a relation for this scan."""
        if "Relation Name" in node:
            return True
        if node.get("Node Type") != "Bitmap Index Scan":
            return False
        name = node.get("Index Name", node.get("Relation Name"))
        if name is None:
            return False
        if self._relations is None:
            return True
        return any(relation in name for relation in self._relations)

    # -------------------------------------------------------------- selector

    def rank_with_context(self, query: str) -> list[tuple[Candidate, CandidateContext]]:
        if query in self._cache:
            return list(self._cache[query])

        rows = self._arm_rows.loc[self._arm_rows["query"] == query]
        if rows.empty:
            raise KeyError(f"Unknown query: {query!r}")

        candidates = list(rows["candidate"])
        keys = list(zip(rows["dop"], rows["plan_id"]))

        # Predict once per distinct plan.
        unique: dict[tuple, dict] = {}
        for key, candidate in zip(keys, candidates):
            if key not in unique:
                unique[key] = self._bao_plan(query, candidate)

        scorable = [k for k, p in unique.items() if p is not None]
        predicted = self._predict({k: unique[k] for k in scorable})

        scores = np.array([predicted.get(k, np.inf) for k in keys])
        order = np.argsort(scores, kind="stable")

        ranked = [
            (
                candidates[i],
                CandidateContext(
                    rank=rank,
                    score=float(scores[i]),
                    score_kind=self.SCORE_KIND,
                    extras={"arm_set": self.arm_set},
                ),
            )
            for rank, i in enumerate(order)
        ]
        self._cache[query] = ranked
        return list(ranked)

    def _predict(self, plans: dict) -> dict:
        """Predicted ms per key; a plan Bao's TreeBuilder rejects is left out (+inf)."""
        if not plans:
            return {}
        keys = list(plans)
        try:
            values = self.model.predict([plans[k] for k in keys]).reshape(-1)
            return dict(zip(keys, map(float, values)))
        except self._featurize.TreeBuilderError:
            pass

        predicted = {}
        for key in keys:  # isolate the plans Bao cannot read
            try:
                predicted[key] = float(self.model.predict([plans[key]]).reshape(-1)[0])
            except self._featurize.TreeBuilderError:
                self.unscorable_plans_ += 1
        return predicted

    def rank(self, query: str) -> list[Candidate]:
        return [candidate for candidate, _ in self.rank_with_context(query)]

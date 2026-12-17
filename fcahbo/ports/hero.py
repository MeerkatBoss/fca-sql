"""HERO (Zinchenko & Iazov, arXiv 2412.02372) as an offline Selector.

Runs HERO's own code (zinchse/hero 9d267c1) on its own data layer: the hbo_bench
``Oracle`` and ``QueryExplorer`` from the submodule commits HERO pins
(hbo_bench 856f1b2, btcnn 43ed42c). Nothing is re-implemented:

- ``fit``: ``Hero(fit_settings).fit(train_queries)``, i.e. HERO's local search over
  hint sets (and dops) for every training query, recorded in its graph storage.
- ranking: the parameters HERO's storage promises for the query's template
  (openGauss "Unique SQL Id"), ordered by HERO's ``estimate_transition``. The
  top-1 is exactly ``Hero.predict``; ``scripts/validate_hero_port.py`` checks this
  and reproduces HERO's published random-split numbers.
- no promised parameter -> empty ranking -> default plan (HERO's abstention).

Benchmarks: JOB and SQ, as in HERO's paper; TPC-H raises ``Unsupported``
(HERO's plan vectorization knows only JOB/SQ operators).

Search settings follow HERO's paper/emulation notebook: ``LOCAL_DEF_DOP_SS`` when
only dop 64 is loaded, ``LOCAL_SS`` when dops 1, 16 and 64 are loaded.

Faithful quirk kept: ``Hero.predict`` returns its best promised parameter even
when no stored transition is close enough to estimate it (estimate -inf). Such
candidates get score +inf here, so a guard can see that HERO had no evidence.

HERO's Oracle needs hbo_bench's *processed* JSON (``process_raw_data.py``, ~700 MB):
``<hbo_root>/data/processed/{JOB,sample_queries,tpch_10gb}``. Set ``hbo_root`` or
``FCAHBO_HERO_DATA``; code paths via ``FCAHBO_HERO_SRC`` (default: the clones
under ``datasets/lqo_data/raw``).
"""

from __future__ import annotations

import math
import os
import sys
from collections.abc import Iterable
from pathlib import Path

from fcahbo.policies import Candidate, CandidateContext
from fcahbo.workload import Unsupported, check_queries


DEFAULT_RAW = Path("datasets/lqo_data/raw")
BENCH_TO_HERO = {"JOB": "JOB", "SQ": "sample_queries", "TPCH": "tpch_10gb"}

_INITIALIZED: set[tuple[str, str]] = set()


def _source_paths() -> list[Path]:
    env = os.environ.get("FCAHBO_HERO_SRC")
    if env:
        return [Path(p) for p in env.split(os.pathsep)]
    return [
        DEFAULT_RAW / "hero" / "src",
        DEFAULT_RAW / "hero_deps" / "hbo_bench" / "src",
        DEFAULT_RAW / "hero_deps" / "btcnn" / "src",
    ]


def _import_hero():
    for path in reversed(_source_paths()):
        if not (path.exists()):
            raise FileNotFoundError(
                f"HERO source path {path} not found; see fcahbo/ports/hero.py"
            )
        if str(path.resolve()) not in sys.path:
            sys.path.insert(0, str(path.resolve()))

    from hbo_bench import local_search_settings
    from hbo_bench.data_config import DEFAULT_DOP, DEFAULT_HINTSET
    from hero import hero, wrappers

    return hero, wrappers, local_search_settings, DEFAULT_HINTSET, DEFAULT_DOP


def hero_data_root(path: str | Path | None = None) -> Path:
    root = Path(path or os.environ.get("FCAHBO_HERO_DATA", DEFAULT_RAW / "hbo_root"))
    if not (root / "data" / "processed").is_dir():
        raise FileNotFoundError(
            f"No processed hbo_bench data under {root}/data/processed; run "
            "hbo_bench's process_raw_data.py (see fcahbo/ports/hero.py)"
        )
    return root


class HeroSelector:
    """HERO's prediction as a ranked selector."""

    SCORE_KIND = "neg_estimated_boost_s"

    def __init__(
        self,
        workload,
        train_queries: Iterable[str],
        settings: str | None = None,
        hbo_root: str | Path | None = None,
    ) -> None:
        queries = check_queries(workload, train_queries, "Training")
        if "TPCH" in getattr(workload, "benchmarks", ()):
            raise Unsupported(
                "HERO supports JOB and SQ only (hbo_bench/vectorization.py: "
                "'works only for JOB and sample_queries'; TPC-H plans have other operators)"
            )
        hero, wrappers, ss_module, default_hs, default_dop = _import_hero()

        if getattr(workload, "default_dop", None) != default_dop:
            raise ValueError(f"HERO's default dop is {default_dop}; load it as default_dop")

        dops = tuple(workload.dops)
        if settings is None:
            settings = {(64,): "LOCAL_DEF_DOP_SS", (1, 16, 64): "LOCAL_SS"}.get(dops)
            if settings is None:
                raise ValueError(f"No HERO search settings for dops {dops}")

        self.workload = workload
        self.settings_name = settings
        self.train_queries = frozenset(queries)
        self._wrappers = wrappers
        self._default = (default_hs, default_dop)

        root = hero_data_root(hbo_root)
        names = [BENCH_TO_HERO[b] for b in workload.benchmarks]
        missing = [n for n in names if (str(root), n) not in _INITIALIZED]
        if missing:
            wrappers.initialize_oracles(str(root), missing)
            _INITIALIZED.update((str(root), n) for n in missing)

        self.model = hero.Hero(getattr(ss_module, settings))
        # HERO explores queries independently; a fixed order keeps the graph
        # storage (and its first-wins tie-breaking) reproducible.
        self.model.fit(sorted(queries))

        self._cache: dict[str, list[tuple[Candidate, CandidateContext]]] = {}

    def rank_with_context(self, query: str) -> list[tuple[Candidate, CandidateContext]]:
        if query in self._cache:
            return list(self._cache[query])

        hero_module = sys.modules["hero.hero"]
        storage = self.model.storage
        params = list(storage.get_promised_parameters(self._wrappers._get_template_id(query)))

        ranked = []
        if params:
            node = hero_module._make_node(query, *self._default)
            estimates = [
                storage.estimate_transition(
                    hero_module.Transition(node, hero_module._make_node(query, *p))
                )
                for p in params
            ]
            # Stable sort by -estimate keeps max()'s first-wins choice on top.
            order = sorted(range(len(params)), key=lambda i: -estimates[i])
            for rank, i in enumerate(order):
                hintset, dop = int(params[i].hintset), int(params[i].dop)
                if dop not in self.workload.dops:
                    continue
                estimate = estimates[i]
                ranked.append((
                    (hintset, dop),
                    CandidateContext(
                        rank=len(ranked),
                        score=math.inf if estimate == -math.inf else -estimate,
                        score_kind=self.SCORE_KIND,
                        extras={"estimated_boost_s": estimate, "settings": self.settings_name},
                    ),
                ))

        self._cache[query] = ranked
        return list(ranked)

    def rank(self, query: str) -> list[Candidate]:
        return [candidate for candidate, _ in self.rank_with_context(query)]

    def hero_predict(self, query: str) -> Candidate:
        """HERO's own prediction (for validation)."""
        _time, param = self.model.predict(query)
        return int(param.hintset), int(param.dop)

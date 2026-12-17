"""Selectors, guard rails and their composition into policies.

Selector   ranks candidates for a query (best first).
GuardRail  judges one candidate: ALLOW, VETO or ABSTAIN.
Policy     maps a query to a candidate, or None for the default.

A selector may also expose ``rank_with_context(query)``, yielding
``(candidate, CandidateContext)`` pairs that carry its score (e.g. predicted
latency). Guard rails that accept a ``context`` argument receive it; this is
what model-aware guards such as Eraser need. Guard rails written as
``decide(query, candidate)`` keep working unchanged.
"""

from __future__ import annotations

import inspect
from collections.abc import Hashable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable


Candidate = Hashable


class Decision(str, Enum):
    ALLOW = "allow"
    VETO = "veto"
    ABSTAIN = "abstain"


@dataclass(frozen=True)
class CandidateContext:
    """What the selector knows about a candidate when it proposes it.

    rank        0 = the selector's top choice
    score       selector score, lower is better; None if the selector has none
    score_kind  what the score means, e.g. "predicted_log_ms"
    extras      any further selector output (read-only)
    """

    rank: int
    score: float | None = None
    score_kind: str | None = None
    extras: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True)
class GuardEvent:
    candidate: Candidate
    decision: Decision
    context: CandidateContext | None = None


@dataclass(frozen=True)
class DecisionRecord:
    """One query's decision.

    proposed / decision describe the selector's TOP-1 candidate and the guard's
    verdict on it, so veto and abstention metrics stay comparable between runs.
    final is what actually runs (None = default plan); events lists every
    candidate the guard looked at.
    """

    query: str
    proposed: Candidate | None
    decision: Decision | None
    final: Candidate | None
    reason: str
    events: tuple[GuardEvent, ...]
    n_vetoed: int = 0
    final_rank: int | None = None  # 0 = top-1 candidate; None = default plan


@runtime_checkable
class Selector(Protocol):
    def rank(self, query: str) -> Iterable[Candidate]:
        ...


@runtime_checkable
class GuardRail(Protocol):
    def decide(self, query: str, candidate: Candidate) -> Decision:
        ...


@runtime_checkable
class Policy(Protocol):
    def __call__(self, query: str) -> Candidate | None:
        ...


def ranked_with_context(
    selector: Selector,
    query: str,
) -> Iterator[tuple[Candidate, CandidateContext]]:
    """Yield (candidate, context) pairs, using the selector's scores if it has them."""
    scored = getattr(selector, "rank_with_context", None)

    if scored is not None:
        for expected_rank, (candidate, context) in enumerate(scored(query)):
            if not isinstance(context, CandidateContext):
                raise TypeError(
                    "rank_with_context must yield (candidate, CandidateContext)"
                )
            if context.rank != expected_rank:
                raise ValueError(
                    f"rank_with_context returned rank {context.rank} "
                    f"at position {expected_rank}"
                )
            yield candidate, context
        return

    for rank, candidate in enumerate(selector.rank(query)):
        yield candidate, CandidateContext(rank=rank)


def accepts_context(guard: GuardRail) -> bool:
    """Whether guard.decide takes a ``context`` argument."""
    try:
        parameters = inspect.signature(guard.decide).parameters
    except (TypeError, ValueError):
        return False

    return "context" in parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )


class AllowAll:
    """Guard rail that never intervenes: GuardedPolicy(s, AllowAll()) == bare s."""

    def decide(
        self,
        query: str,
        candidate: Candidate,
        context: CandidateContext | None = None,
    ) -> Decision:
        return Decision.ALLOW


class SelectorPolicy:
    """A bare selector as a policy: run its top-1 candidate, default if it has none."""

    def __init__(self, selector: Selector) -> None:
        self.selector = selector

    def decide(self, query: str) -> DecisionRecord:
        for candidate, context in ranked_with_context(self.selector, query):
            return DecisionRecord(
                query=query,
                proposed=candidate,
                decision=None,
                final=candidate,
                reason="selector_top1",
                events=(),
                final_rank=context.rank,
            )

        return DecisionRecord(
            query=query,
            proposed=None,
            decision=None,
            final=None,
            reason="no_candidates",
            events=(),
        )

    def __call__(self, query: str) -> Candidate | None:
        return self.decide(query).final


class GuardedPolicy:
    """Compose a ranked selector with a guard rail.

    mode:
      "strict"     run a candidate only on ALLOW; ABSTAIN -> default plan
      "veto_only"  run a candidate unless VETO; ABSTAIN -> run it
    on_veto (proposal p.26: "default plan or the next-ranked allowed hint set"):
      "default"    VETO -> default plan. Never worse than the bare selector.
      "next"       VETO -> try the next ranked candidate. Can be worse than
                   the bare selector, because lower-ranked candidates are
                   less reliable.
    max_candidates limits how many candidates "next" may look at (None = all).
    """

    MODES = {"strict", "veto_only"}
    ON_VETO = {"default", "next"}

    def __init__(
        self,
        selector: Selector,
        guard: GuardRail,
        mode: str = "strict",
        on_veto: str = "default",
        max_candidates: int | None = None,
    ):
        if mode not in self.MODES:
            raise ValueError(f"Unknown mode: {mode}")
        if on_veto not in self.ON_VETO:
            raise ValueError(f"Unknown on_veto: {on_veto}")
        if max_candidates is not None and max_candidates < 1:
            raise ValueError("max_candidates must be >= 1")

        self.selector = selector
        self.guard = guard
        self.mode = mode
        self.on_veto = on_veto
        self.max_candidates = max_candidates
        self._pass_context = accepts_context(guard)

    def _judge(
        self,
        query: str,
        candidate: Candidate,
        context: CandidateContext,
    ) -> Decision:
        if self._pass_context:
            decision = self.guard.decide(query, candidate, context=context)
        else:
            decision = self.guard.decide(query, candidate)

        if not isinstance(decision, Decision):
            raise TypeError("GuardRail.decide must return Decision")

        return decision

    def decide(self, query: str) -> DecisionRecord:
        events: list[GuardEvent] = []
        first: GuardEvent | None = None

        def record(final, rank, reason) -> DecisionRecord:
            return DecisionRecord(
                query=query,
                proposed=None if first is None else first.candidate,
                decision=None if first is None else first.decision,
                final=final,
                reason=reason,
                events=tuple(events),
                n_vetoed=sum(e.decision is Decision.VETO for e in events),
                final_rank=rank,
            )

        for candidate, context in ranked_with_context(self.selector, query):
            if (
                self.max_candidates is not None
                and context.rank >= self.max_candidates
            ):
                break

            decision = self._judge(query, candidate, context)

            event = GuardEvent(candidate, decision, context)
            events.append(event)
            first = first or event

            if decision is Decision.ALLOW:
                return record(candidate, context.rank, "allow")

            if decision is Decision.ABSTAIN:
                if self.mode == "veto_only":
                    return record(
                        candidate, context.rank, "abstain_allowed_in_veto_only"
                    )
                return record(None, None, "abstain_fallback_to_default")

            # VETO
            if self.on_veto == "default":
                return record(None, None, "veto_fallback_to_default")

        if events:
            return record(None, None, "all_candidates_vetoed")

        return record(None, None, "no_candidates")

    def __call__(self, query: str) -> Candidate | None:
        return self.decide(query).final

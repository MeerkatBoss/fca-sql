from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Protocol


Candidate = tuple[int, int]


class Decision(str, Enum):
    ALLOW = "allow"
    VETO = "veto"
    ABSTAIN = "abstain"


@dataclass(frozen=True)
class GuardEvent:
    candidate: Candidate
    decision: Decision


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


class Selector(Protocol):
    def rank(self, query: str) -> Iterable[Candidate]:
        ...


class GuardRail(Protocol):
    def decide(self, query: str, candidate: Candidate) -> Decision:
        ...


class AllowAll:
    def decide(self, query: str, candidate: Candidate) -> Decision:
        return Decision.ALLOW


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
    """

    MODES = {"strict", "veto_only"}
    ON_VETO = {"default", "next"}

    def __init__(
        self,
        selector: Selector,
        guard: GuardRail,
        mode: str = "strict",
        on_veto: str = "default",
    ):
        if mode not in self.MODES:
            raise ValueError(f"Unknown mode: {mode}")
        if on_veto not in self.ON_VETO:
            raise ValueError(f"Unknown on_veto: {on_veto}")

        self.selector = selector
        self.guard = guard
        self.mode = mode
        self.on_veto = on_veto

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

        for rank, candidate in enumerate(self.selector.rank(query)):
            decision = self.guard.decide(query, candidate)

            if not isinstance(decision, Decision):
                raise TypeError("GuardRail.decide must return Decision")

            event = GuardEvent(candidate, decision)
            events.append(event)
            first = first or event

            if decision is Decision.ALLOW:
                return record(candidate, rank, "allow")

            if decision is Decision.ABSTAIN:
                if self.mode == "veto_only":
                    return record(
                        candidate, rank, "abstain_allowed_in_veto_only"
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

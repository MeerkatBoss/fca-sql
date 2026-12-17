"""Per-query workload metrics from the project proposal."""

import numpy as np
import pandas as pd


def performance_metrics(records: pd.DataFrame) -> dict:
    required = {"default_ms", "exec_ms"}
    missing = required - set(records.columns)
    if missing:
        raise KeyError(
            f"Missing metric columns: {sorted(missing)}"
        )

    if records.empty:
        raise ValueError("Cannot compute metrics for zero queries")

    default_ms = records["default_ms"].astype(float)
    exec_ms = records["exec_ms"].astype(float)

    if default_ms.isna().any() or exec_ms.isna().any():
        raise ValueError("Metric inputs contain NaN")

    if (default_ms <= 0).any() or (exec_ms <= 0).any():
        raise ValueError("Metric inputs must be positive")

    rel_latency = exec_ms / default_ms
    speedup = default_ms / exec_ms

    regression_time = (exec_ms - default_ms).clip(lower=0)
    benefit_time = (default_ms - exec_ms).clip(lower=0)

    return {
        # Eraser: R sums positive regressions, B sums benefits.
        "R": float(regression_time.sum()),
        "B": float(benefit_time.sum()),

        # Geometric mean of per-query default/selected speedups.
        "gm_speedup": float(
            np.exp(np.log(speedup).mean())
        ),

        # Tail latency uses effective per-query execution time.
        "p95_latency_ms": float(
            exec_ms.quantile(0.95, interpolation="linear")
        ),
        "p99_latency_ms": float(
            exec_ms.quantile(0.99, interpolation="linear")
        ),

        "worst_rel_latency": float(rel_latency.max()),
        "degradation_rate": float(
            (rel_latency >= 1.2).mean()
        ),
        "degradation_queries": int(
            (rel_latency >= 1.2).sum()
        ),
        "regression_queries": int(
            (rel_latency > 1.0).sum()
        ),
        "benefit_queries": int(
            (rel_latency < 1.0).sum()
        ),
    }

def _ratio(numerator, denominator):
    if denominator == 0:
        return float("nan")
    return float(numerator / denominator)


def guard_metrics(events: pd.DataFrame) -> dict:
    """Качество решений guard по фактически рассмотренным кандидатам."""
    if events.empty:
        return {
            "guard_decisions": 0,
            "vetoed": 0,
            "abstained": 0,
            "regression_proposals": 0,
            "vetoed_regressions": 0,
            "beneficial_proposals": 0,
            "false_vetoes": 0,
            "veto_precision": float("nan"),
            "veto_recall": float("nan"),
            "false_veto_rate": float("nan"),
            "abstention_rate": float("nan"),
        }

    required = {"decision", "label"}
    missing = required - set(events.columns)
    if missing:
        raise KeyError(
            f"Missing guard-event columns: {sorted(missing)}"
        )

    veto = events["decision"] == "veto"
    abstain = events["decision"] == "abstain"
    regression = events["label"] == "regression"
    beneficial = events["label"] == "improvement"

    vetoed_regressions = int((veto & regression).sum())
    false_vetoes = int(
        ((veto | abstain) & beneficial).sum()
    )

    return {
        "guard_decisions": len(events),
        "vetoed": int(veto.sum()),
        "abstained": int(abstain.sum()),
        "regression_proposals": int(regression.sum()),
        "vetoed_regressions": vetoed_regressions,
        "beneficial_proposals": int(beneficial.sum()),
        "false_vetoes": false_vetoes,

        "veto_precision": _ratio(
            vetoed_regressions,
            int(veto.sum()),
        ),
        "veto_recall": _ratio(
            vetoed_regressions,
            int(regression.sum()),
        ),
        "false_veto_rate": _ratio(
            false_vetoes,
            int(beneficial.sum()),
        ),
        "abstention_rate": _ratio(
            int(abstain.sum()),
            len(events),
        ),
    }


def guard_comparison_metrics(
    bare_records: pd.DataFrame,
    guarded_records: pd.DataFrame,
) -> dict:
    """Сравнение одного selector'а без guard'а и с guard'ом."""
    paired = bare_records.merge(
        guarded_records,
        on="query",
        suffixes=("_bare", "_guarded"),
        validate="one_to_one",
    )

    if len(paired) != len(bare_records) or len(paired) != len(guarded_records):
        raise ValueError(
            "Bare and guarded evaluations contain different queries"
        )

    if not np.allclose(
        paired["default_ms_bare"],
        paired["default_ms_guarded"],
    ):
        raise ValueError(
            "Default latencies differ between evaluations"
        )

    bare = performance_metrics(
        paired.rename(columns={
            "default_ms_bare": "default_ms",
            "exec_ms_bare": "exec_ms",
        })[["default_ms", "exec_ms"]]
    )
    guarded = performance_metrics(
        paired.rename(columns={
            "default_ms_guarded": "default_ms",
            "exec_ms_guarded": "exec_ms",
        })[["default_ms", "exec_ms"]]
    )

    removed_regression = (
        float("nan")
        if bare["R"] == 0
        else float(1.0 - guarded["R"] / bare["R"])
    )
    kept_benefit = (
        float("nan")
        if bare["B"] == 0
        else float(guarded["B"] / bare["B"])
    )

    return {
        "bare_R": bare["R"],
        "guarded_R": guarded["R"],
        "bare_B": bare["B"],
        "guarded_B": guarded["B"],
        "removed_regression": removed_regression,
        "kept_benefit": kept_benefit,
    }
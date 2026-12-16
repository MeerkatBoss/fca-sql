"""Flat planning-time features of hbo_bench candidates, shared by GBDT baselines."""

import numpy as np
import pandas as pd


HINT_FEATURES = (
    "off_nestloop",
    "off_mergejoin",
    "off_hashjoin",
    "off_bitmapscan",
    "off_indexonlyscan",
    "off_indexscan",
    "off_seqscan",
)


def uses_dop(frame: pd.DataFrame) -> bool:
    """dop is a feature only when the workload spans more than one dop."""
    return "dop" in frame.columns and frame["dop"].nunique() > 1


def hint_plan_features(frame: pd.DataFrame, include_dop: bool = False) -> pd.DataFrame:
    """Hint bits, log planning time, log root row estimate, same-plan flag[, dop].

    Column order is fixed; models trained on one call can score another.
    """
    required = set(HINT_FEATURES) | {"planning_ms", "est_rows", "same_plan_as_default"}
    if include_dop:
        required.add("dop")

    missing = required - set(frame.columns)
    if missing:
        raise KeyError(
            f"Workload frame lacks hint-plan feature columns: {sorted(missing)}"
        )

    features = frame[list(HINT_FEATURES)].astype(int).copy()

    features["planning_ms_log"] = np.log1p(frame["planning_ms"].clip(lower=0))
    features["est_rows_log"] = np.log1p(frame["est_rows"].clip(lower=0))
    features["same_plan_as_default"] = frame["same_plan_as_default"].astype(int)

    if include_dop:
        features["dop"] = frame["dop"].astype(int)

    return features

from pathlib import Path

import pandas as pd


class LehmannSplits:
    def __init__(
        self,
        root: str | Path = "datasets/lehmann",
        workload: str = "job",
    ) -> None:
        path = Path(root) / "lehmann_splits.csv"
        frame = pd.read_csv(path)

        self.frame = frame.loc[
            frame["workload"] == workload
        ].reset_index(drop=True)
        self.workload = workload

        if self.frame.empty:
            raise ValueError(f"No splits for workload={workload!r}")

        key = ["split", "set", "query"]
        if self.frame.duplicated(key).any():
            raise ValueError("Duplicate (split, set, query) rows")

        for split, group in self.frame.groupby("split"):
            train = set(
                group.loc[group["set"] == "train", "query"]
            )
            test = set(
                group.loc[group["set"] == "test", "query"]
            )

            if not train or not test:
                raise ValueError(
                    f"Split {split!r} must contain train and test"
                )

            if train & test:
                raise ValueError(
                    f"Train/test overlap in split {split!r}"
                )

    @property
    def split_names(self) -> tuple[str, ...]:
        return tuple(sorted(self.frame["split"].unique()))

    def queries(self, split: str, part: str) -> tuple[str, ...]:
        if part not in {"train", "test"}:
            raise ValueError("part must be 'train' or 'test'")

        selected = self.frame.loc[
            (self.frame["split"] == split)
            & (self.frame["set"] == part),
            "query",
        ]

        if selected.empty:
            raise KeyError(
                f"Unknown split/part: {split!r}, {part!r}"
            )

        return tuple(sorted(selected.unique()))

from pathlib import Path

import pandas as pd


class HboRuns:
    """Offline access to hbo_runs.parquet for one benchmark and dop."""

    def __init__(
        self,
        root: str | Path = "datasets/hbo_bench",
        benchmark: str = "JOB",
        dop: int = 64,
    ) -> None:
        path = Path(root) / "hbo_runs.parquet"
        frame = pd.read_parquet(path)

        selected = frame.loc[
            (frame["benchmark"] == benchmark) & (frame["dop"] == dop)
        ].reset_index(drop=True)

        if selected.empty:
            raise ValueError(
                f"No rows for benchmark={benchmark!r}, dop={dop}"
            )

        key = ["query", "hintset"]
        if selected.duplicated(key).any():
            raise ValueError("Duplicate (query, hintset) rows")

        hintsets_per_query = selected.groupby("query")["hintset"].nunique()
        if not hintsets_per_query.eq(128).all():
            raise ValueError("Each query must contain exactly 128 hint sets")

        self.benchmark = benchmark
        self.dop = dop
        self.frame = selected
        self._lookup = selected.set_index(key, drop=False, verify_integrity=True)

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def queries(self) -> tuple[str, ...]:
        return tuple(sorted(self.frame["query"].unique()))

    def get(self, query: str, hintset: int) -> pd.Series:
        """Return one run; hintset=0 is the default plan."""
        if not 0 <= hintset <= 127:
            raise ValueError("hintset must be in [0, 127]")

        try:
            return self._lookup.loc[(query, hintset)]
        except KeyError as exc:
            raise KeyError(
                f"Unknown query/hintset: {query!r}, {hintset}"
            ) from exc

    def default(self, query: str) -> pd.Series:
        return self.get(query, 0)

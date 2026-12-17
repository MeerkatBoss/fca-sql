"""Original entry point: JOB, dop 64, all nine Lehmann splits.

Equivalent to ``python -m fcahbo.eval.run --output .tmp/job_dop64_all_splits``.
"""

from pathlib import Path

from fcahbo.eval.run import main as run_main


OUTPUT = Path(".tmp/job_dop64_all_splits")


def main():
    tables = run_main(["--dops", "64", "--output", str(OUTPUT)])

    summary = tables["summary"]
    comparisons = tables["guard_comparisons"]

    assert summary["split"].nunique() == 9
    assert len(summary) == 9 * 9
    assert len(comparisons) == 9 * 4

    print(
        comparisons[
            ["split_type", "split", "policy", "removed_regression", "kept_benefit"]
        ].to_string(index=False)
    )
    print("ALL NINE SPLIT EVALUATIONS PASSED")


if __name__ == "__main__":
    main()

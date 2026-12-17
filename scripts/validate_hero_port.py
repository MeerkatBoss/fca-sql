"""Check the HERO port against HERO itself and against HERO's published results.

For each of the 10 seeds in HERO's artifact ``JOB_random_split_reports.json``
(LOCAL search, all dops), train ``HeroSelector`` on the published training
queries and check, for every published test query:

1. adapter top-1 (or default when it abstains) == ``Hero.predict``;
2. == the prediction HERO published;
3. execution-time totals from ``OfflineEvaluator`` == HERO's ``def_ex`` /
   ``custom_ex`` (seconds; finished runs only, which is all of them here).

Usage: python scripts/validate_hero_port.py [n_seeds]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fcahbo.eval.offline import OfflineEvaluator  # noqa: E402
from fcahbo.io.hbo import HboWorkload  # noqa: E402
from fcahbo.policies import SelectorPolicy  # noqa: E402
from fcahbo.ports.hero import DEFAULT_RAW, HeroSelector  # noqa: E402


ARTIFACT = (
    DEFAULT_RAW / "hero" / "src" / "hero" / "experiments" / "emulation"
    / "artifacts" / "JOB_random_split_reports.json"
)


def main(n_seeds: int = 10) -> None:
    reports = json.loads(ARTIFACT.read_text())

    def pick(workload):
        return [
            r for r in reports
            if r["model"] == "Hero" and r["workload"] == workload
            and r["searching_settings"] == "LOCAL"
        ]

    trains, tests = pick("JOB[train]"), pick("JOB[test]")
    workload = HboWorkload(benchmarks="JOB", dops=(1, 16, 64))
    evaluator = OfflineEvaluator(workload)

    failures = 0
    for seed in range(n_seeds):
        train = [p[0] for p in trains[seed]["predictions"]]
        published = {p[0]: (p[1], p[2]) for p in tests[seed]["predictions"]}
        test = list(published)

        selector = HeroSelector(workload, train)
        policy = SelectorPolicy(selector)

        ours = {q: policy(q) or workload.default_candidate(q) for q in test}
        hero = {q: selector.hero_predict(q) for q in test}

        vs_hero = sum(ours[q] == hero[q] for q in test)
        vs_published = sum(ours[q] == published[q] for q in test)

        metrics = evaluator.evaluate(policy, test)
        run_s = evaluator.records_["run_ms"].sum() / 1000
        default_s = evaluator.records_["default_run_ms"].sum() / 1000

        ok = (
            vs_hero == len(test)
            and vs_published == len(test)
            and abs(run_s - tests[seed]["custom_ex"]) < 1e-6 * max(1.0, run_s)
            and abs(default_s - tests[seed]["def_ex"]) < 1e-6 * max(1.0, default_s)
        )
        failures += not ok

        print(
            f"seed {seed}: =Hero.predict {vs_hero}/{len(test)}  "
            f"=published {vs_published}/{len(test)}  "
            f"exec s ours/published {run_s:.4f}/{tests[seed]['custom_ex']:.4f}  "
            f"default {default_s:.4f}/{tests[seed]['def_ex']:.4f}  "
            f"boost {metrics['e2e_boost']:+.4f}  {'OK' if ok else 'MISMATCH'}"
        )

    print("HERO PORT VALIDATED" if not failures else f"{failures} SEEDS MISMATCH")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)

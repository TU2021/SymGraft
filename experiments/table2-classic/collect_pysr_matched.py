"""Verify the aligned PySR campaign from archived forecasts and aggregate all seeds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from pysr_matched_batch import SEEDS
from run import SR_SCIENTIST_SEARCH, archived_scores

PROJECT = Path(__file__).resolve().parents[2]

DATA = PROJECT / "data/benchmarks/LSR-Synth"
DOMAINS = ("chem_react", "matsci", "phys_osc", "bio_pop_growth", "overall")
THRESHOLDS = ("0.01", "0.001")


def load_scores(archive, seed, tasks):
    root = archive / f"seed-{seed}" / "pysr"
    expected = {row["task_id"] for row in tasks}
    assert {p.parent.name for p in root.glob("*/result.json")} == expected
    assert {p.parent.name for p in root.glob("*/predictions.npz")} == expected
    config = json.loads(json.dumps(SR_SCIENTIST_SEARCH))
    results = []
    for row in tasks:
        tid = row["task_id"]
        home = root / tid
        result = json.loads((home / "result.json").read_text())
        assert (result["task"], result["method"], result["seed"]) == (tid, "pysr", seed)
        assert result["pysr_preset"] == "sr-scientist" and result["search_config"] == config
        scores = archived_scores(home, DATA / tid, result)
        for split, by_threshold in scores.items():
            for tol in THRESHOLDS:
                n = by_threshold[tol]["n"]
                hits = by_threshold[tol]["passed"]
                results.append({
                    "task": tid, "domain": row["source"].split("/")[-1], "split": split,
                    "tol": tol, "fraction": hits / n, "all_points": hits == n,
                    "sr_scientist_pass": hits / n > .95,
                })
    return results


def aggregate(results, seed):
    rows = []
    for split, domains in (("test", DOMAINS), ("ood_test", ("overall",))):
        for domain in domains:
            for tol in THRESHOLDS:
                selected = [r for r in results if r["split"] == split and r["tol"] == tol
                            and (domain == "overall" or r["domain"] == domain)]
                n = len({r["task"] for r in selected})
                assert len(selected) % n == 0
                repetitions = len(selected) // n
                rows.append(dict(
                    seed=seed, split=split, domain=domain, tolerance=tol, tasks=n,
                    point_accuracy=100 * np.mean([r["fraction"] for r in selected]),
                    all_points_count=sum(r["all_points"] for r in selected) / repetitions,
                    sr_scientist_task_accuracy=100 * np.mean([r["sr_scientist_pass"] for r in selected]),
                ))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    tasks = json.loads((DATA / "tasks.json").read_text())
    assert len(tasks) == len({r["task_id"] for r in tasks}) == 129
    by_seed = {seed: load_scores(args.archive, seed, tasks) for seed in SEEDS}
    all_rows = [r for seed in SEEDS for r in by_seed[seed]]
    summary = [r for seed in SEEDS for r in aggregate(by_seed[seed], seed)]
    summary += aggregate(all_rows, "mean")
    with (args.archive / "PySR-SRScientist-summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps([r for r in summary if r["seed"] == "mean" and r["domain"] == "overall"]))


if __name__ == "__main__":
    main()

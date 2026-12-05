"""Recalculate Table V from per-task alignment scores. Requires Python 3.9+."""
import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("Qwen3-Coder-30B-A3B-Instruct", "Qwen3.5-9B")
METHODS = ("LaSR", "LLM-SR", "EvoSR", "CoEvo", "SR-Scientist", "RESTART",
           "IGSR", "SymGraft", "SymGraft+RL")
TASKS = {f"synth-{i:04d}" for i in range(129)}


def read_csv(name):
    with (HERE / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def aggregate(rows):
    diagnostic = []
    passed = 0
    precision = []
    recall = []
    operations = []
    no_replay = 0
    for row in rows:
        errors = [float(row[s + "_nmse"]) for s in ("id", "ood", "diagnostic")]
        if any(math.isnan(v) or v < 0 for v in errors):
            raise ValueError("Invalid NMSE: " + row["task"])
        hit = int(max(errors) <= 1e-6)
        diagnostic.append(errors[2])
        passed += hit
        state = row["term_status"]
        if state == "compared":
            matched, candidate, reference = (int(row[k]) for k in
                                            ("matched_terms", "candidate_terms", "reference_terms"))
            if not (0 <= matched <= min(candidate, reference) and min(candidate, reference) > 0):
                raise ValueError("Invalid term counts: " + row["task"])
            p, r = matched / candidate, matched / reference
            operations.append(int(row["operations"]))
        elif state in ("unsupported", "no_replay"):
            p, r = 0.0, 0.0
            no_replay += int(state == "no_replay")
            if state == "no_replay" and not all(math.isinf(v) for v in errors):
                raise ValueError("Missing replay must have infinite errors: " + row["task"])
        else:
            raise ValueError("Unknown term status: " + state)
        if (hit, p, r) != (int(row["all_split_agreement"]), float(row["precision"]), float(row["recall"])):
            raise ValueError("Per-task score mismatch: " + row["task"])
        precision.append(p)
        recall.append(r)
    return dict(tasks=len(rows), diagnostic_median_nmse=statistics.median(diagnostic),
                all_splits_count=passed, all_splits_pct=100 * passed / len(rows),
                precision_pct=100 * statistics.mean(precision), recall_pct=100 * statistics.mean(recall),
                median_operations=statistics.median(operations), no_replay=no_replay)


def recalculate():
    groups = defaultdict(list)
    for row in read_csv("task_scores.csv"):
        groups[row["model"], row["method"]].append(row)
    expected = [(m, a) for m in MODELS for a in METHODS]
    if set(groups) != set(expected):
        raise ValueError("Unexpected model or method coverage")
    results = []
    for model, method in expected:
        rows = groups[model, method]
        if len(rows) != len(TASKS) or {r["task"] for r in rows} != TASKS:
            raise ValueError(f"Missing or duplicated tasks: {model}, {method}")
        results.append(dict(model=model, method=method, **aggregate(rows)))
    return results


def display(row):
    return dict(model=row["model"], method=row["method"],
                diagnostic_median_nmse=f"{row['diagnostic_median_nmse']:.2e}",
                all_splits_pct=f"{row['all_splits_pct']:.2f}", all_splits_count=str(row["all_splits_count"]),
                precision_pct=f"{row['precision_pct']:.2f}", recall_pct=f"{row['recall_pct']:.2f}",
                median_operations=f"{row['median_operations']:g}")


def check(results):
    summaries = read_csv("summary.csv")
    indexed = {(r["model"], r["method"]): r for r in summaries}
    if len(indexed) != len(summaries) or len(indexed) != len(results):
        raise ValueError("Unexpected summary coverage")
    for row in results:
        saved = indexed[row["model"], row["method"]]
        for field in row.keys() - {"model", "method"}:
            if float(saved[field]) != row[field]:
                raise ValueError(f"Summary mismatch: {row['model']}, {row['method']}, {field}")
    if [display(r) for r in results] != read_csv("table.csv"):
        raise ValueError("Displayed values differ from table.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Also compare the full and displayed summaries")
    args = parser.parse_args()
    results = recalculate()
    if args.check:
        check(results)
    paper = [display(r) for r in results]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(paper[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(paper)


if __name__ == "__main__":
    main()

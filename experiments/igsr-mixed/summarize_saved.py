"""Summarize fully saved IGSR + mixed-fit results using Table II point accuracy."""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    state = json.loads((run / "resource/status.json").read_text())
    assert state["phase"] == "COMPLETE" and state["completed"] == 129, state
    tasks = sorted((run / "resource/tasks/private").glob("*.json"))
    assert len(tasks) == 129
    totals = {"ID": [], "OOD": []}
    rows = []
    for f in tasks:
        task = json.loads(f.read_text())
        tid = task["task_id"]
        d = run / "results" / tid
        status = json.loads((d / "response-budget.json").read_text())
        assert status["responses"] == 1000 and status["inflight"] == status["uncertain"] == 0
        final = json.loads((d / "final.json").read_text())
        score = json.loads((d / "score.json").read_text())
        assert final["task_id"] == tid and final["method"] == "IGSR + Mixed Fit" and not final["hidden_used_in_search"]
        assert not score["parameters_refitted"]
        record = {"task_id": tid, "source": task["source"]}
        npz = d / "final-predictions.npz"
        predictions = {}
        if npz.exists():
            with np.load(npz, allow_pickle=False) as z:
                predictions = dict(z)
        for split, truth_path, prediction_key in (
            ("ID", task["ground_truth"]["reward_path"], "hidden_prediction"),
            ("OOD", task["ood_path"], "ood_prediction"),
        ):
            with np.load(truth_path, allow_pickle=False) as data:
                y = data["points"][:, 0]
            pred = predictions.get(prediction_key)
            if pred is None or not np.isfinite(pred).all():
                values = {"0.01": 0.0, "0.001": 0.0, "nmse": float("inf")}
            else:
                assert y.shape == pred.shape
                zero = np.abs(y) <= 1e-8
                diff = np.abs((pred[~zero] - y[~zero]) / y[~zero])
                zero_hits = int(np.sum(np.abs(pred[zero] - y[zero]) <= 1e-9))
                values = {str(t): float((zero_hits + np.sum(diff < t)) / len(y)) for t in (.01, .001)}
                values["nmse"] = float(np.mean((pred - y) ** 2) / np.var(y))
            record[split] = {k: v if np.isfinite(v) else "inf" for k, v in values.items()}
            totals[split].append(values)
        rows.append(record)
    overall = {
        split: {"0.01": 100 * statistics.mean(x["0.01"] for x in values),
                "0.001": 100 * statistics.mean(x["0.001"] for x in values),
                "median_nmse": statistics.median(x["nmse"] for x in values)}
        for split, values in totals.items()
    }
    print(json.dumps({"backbone": state["backbone"], "tasks": 129, "overall": overall, "rows": rows},
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

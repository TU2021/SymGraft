"""Fit one seed on LSR-Synth fitting data, then replay one frozen model on both test splits."""
import argparse
import json
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path.home() / "symgraft-20261203"
scorer_dir = Path(__file__).resolve().parents[2] / "results"
if not (scorer_dir / "score_predictions.py").is_file():
    scorer_dir = ROOT / "results"
sys.path.insert(0, str(scorer_dir))
from score_predictions import score_predictions

DATA = ROOT / "data/benchmarks/LSR-Synth"

SR_SCIENTIST_SEARCH = {
    "binary_operators": ["+", "-", "*", "/", "^"],
    "unary_operators": ["exp", "log", "sqrt", "sin", "cos"],
    "maxsize": 30,
    "max_evals": 100_000,
    "niterations": 125,
    "ncycles_per_iteration": 550,
    "populations": 15,
    "population_size": 33,
    "weight_randomize": 0.1,
    "nested_constraints": {
        "sin": {"sin": 0, "cos": 0},
        "cos": {"sin": 0, "cos": 0},
        "exp": {"exp": 0, "log": 0},
        "log": {"exp": 0, "log": 0},
        "sqrt": {"sqrt": 0},
    },
    "constraints": {"sin": 10, "cos": 10, "exp": 20, "log": 20, "sqrt": 20, "^": (-1, 20)},
}


def point_scores(y, pred):
    result = score_predictions(y, pred)
    n = result["n_points"]
    return {tol: dict(passed=hits, n=n, all=hits == n)
            for tol, hits in result["correct_points"].items()}


SCORING_RULE = "near-zero-absolute-error"


def archived_scores(directory, target_dir, record):
    scores = {}
    with np.load(directory / "predictions.npz", allow_pickle=False) as predictions:
        for split in ("test", "ood_test"):
            with np.load(target_dir / (split + ".npz"), allow_pickle=False) as data:
                scores[split] = point_scores(data["points"][:, 0], predictions[split])
    if record.get("scoring_rule") == SCORING_RULE and record["scores"] != scores:
        raise ValueError(f"Archived scores disagree with frozen predictions in {directory}")
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["pysr", "lasgp"])
    parser.add_argument("task")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pysr-preset", choices=("original", "sr-scientist"), default="original")
    args = parser.parse_args()
    task, seed = args.task, args.seed
    matched = args.pysr_preset == "sr-scientist"
    if matched and args.method != "pysr":
        parser.error("The SR-Scientist preset applies only to PySR.")
    dest = Path.cwd() / ("pilot" if args.pilot else "results")
    if matched:
        dest /= f"seed-{seed}"
    dest = dest / args.method / task
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "result.json").is_file():
        saved = json.loads((dest / "result.json").read_text())
        assert (saved["task"], saved["method"], saved["seed"]) == (task, args.method, seed)
        if matched:
            assert (saved["task"], saved["seed"], saved["pysr_preset"]) == (task, seed, args.pysr_preset)
            assert (dest / "predictions.npz").is_file()
        if saved.get("scoring_rule") != SCORING_RULE:
            saved["scores"] = archived_scores(dest, DATA / task, saved)
            saved["scoring_rule"] = SCORING_RULE
            with NamedTemporaryFile("w", dir=dest, delete=False) as tmp:
                json.dump(saved, tmp, indent=2)
            Path(tmp.name).replace(dest / "result.json")
        return
    budget = 10 if args.pilot else (None if matched else 1800)
    xy = np.load(DATA / task / "train.npz")["points"]
    x, y = xy[:, 1:], xy[:, 0]
    if args.method == "pysr":
        from pysr import PySRRegressor
        search = SR_SCIENTIST_SEARCH if matched else {
            "binary_operators": ["+", "-", "*", "/"],
            "unary_operators": ["sin", "cos", "exp", "log", "sqrt", "square"],
            "maxsize": 50, "max_evals": 1_000_000, "niterations": 1000,
        }
        solver = PySRRegressor(
            **search, model_selection="accuracy", timeout_in_seconds=budget,
            parallelism="serial", deterministic=True, random_state=seed,
            precision=64, verbosity=0, progress=False,
            output_directory=str(dest), run_id="hof",
        )
    else:
        from evolutionary_forest.learners import LASGPLearner
        solver = LASGPLearner(random_state=seed, n_process=1, time_limit=budget,
                              **({"n_gen":1,"n_pop":20} if args.pilot else {}))
    started = time.monotonic()
    cpu_start = time.process_time()
    solver.fit(x, y)
    fit_seconds = time.monotonic() - started
    fit_cpu = time.process_time() - cpu_start
    if args.method == "pysr":
        equation = str(solver.sympy())
    else:
        equation = str(solver.model())
    scores = {}
    output = {}
    for split in ("test","ood_test"):
        points = np.load(DATA / task / (split + ".npz"))["points"]
        pred = np.asarray(solver.predict(points[:,1:]), dtype=float).reshape(-1)
        scores[split] = point_scores(points[:,0],pred)
        output[split]=pred
    np.savez_compressed(dest / "predictions.npz", **output)
    record=dict(task=task,method=args.method, seed=seed, fit_seconds=fit_seconds,
                fit_cpu_seconds=fit_cpu, equation=equation, scores=scores,
                search_stats={}, budget_seconds=budget, scoring_rule=SCORING_RULE)
    if matched:
        record["pysr_preset"] = args.pysr_preset
        record["search_config"] = search
        record["selection"] = "minimum_training_loss"
    temp = dest / "result.tmp"
    temp.write_text(json.dumps(record, indent=2, allow_nan=False))
    temp.replace(dest / "result.json")
    print(task,args.method,fit_seconds,flush=True)


if __name__=="__main__":
    main()

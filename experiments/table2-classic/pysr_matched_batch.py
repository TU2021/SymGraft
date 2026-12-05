"""Run one disjoint shard of the three-seed, appendix-configured PySR campaign."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import subprocess

SEEDS = (42, 43, 44)
HERE = Path(__file__).resolve().parent
DATA = Path.home() / "symgraft-20261203/data/benchmarks/LSR-Synth/tasks.json"


def execute(task, seed):
    log = HERE / "logs" / f"seed-{seed}" / f"{task}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as output:
        completed = subprocess.run(
            ["bash", str(HERE / "task.sh"), "pysr", task,
             "--pysr-preset", "sr-scientist", "--seed", str(seed)],
            cwd=HERE, stdout=output, stderr=subprocess.STDOUT, check=False,
        )
    return task, seed, completed.returncode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    targets = [row["task_id"] for row in json.loads(DATA.read_text())]
    assert len(targets) == len(set(targets)) == 129
    jobs = [(task, seed) for task in targets for seed in SEEDS][args.shard::2]
    with (HERE / f"shard-{args.shard}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps({"shard": args.shard, "workers": args.workers, "assigned": len(jobs)}), flush=True)
        failed = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(execute, task, seed) for task, seed in jobs]
            for future in as_completed(futures):
                task, seed, code = future.result()
                print(json.dumps({"task": task, "seed": seed, "exit_code": code}), flush=True)
                failed += code != 0
        if failed:
            raise SystemExit(f"{failed} tasks failed. See task logs.")


if __name__ == "__main__":
    main()

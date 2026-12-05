"""Materialize repository-relative dataset paths for a selected experiment."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = {
    "synth": "LSR-Synth",
    "transform": "LSR-Transform",
    "fourcase": "FourCase",
}
ADAPTERS = ("coevo", "evosr", "igsr", "lasr", "llm-sr", "restart")


def local_paths(value):
    if isinstance(value, dict):
        return {key: local_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [local_paths(item) for item in value]
    if isinstance(value, str) and value.startswith("data/") and value.endswith(".npz"):
        path = ROOT / value
        if not path.is_file():
            raise FileNotFoundError(path)
        return str(path)
    return value


def transfer(dest, data):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(local_paths(data), indent=2, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, choices=BENCHMARKS)
    parser.add_argument("--method", default="symgraft", choices=("symgraft", *ADAPTERS))
    parser.add_argument("--task", help="Optional task ID or FourCase seed-specific task ID")
    parser.add_argument("--noise", choices=("0.001", "0.01", "0.1"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.noise and (args.suite != "synth" or args.method != "symgraft"):
        parser.error("--noise is available for the SymGraft LSR-Synth manifest.")

    if args.method == "symgraft":
        source = ROOT / "data/benchmarks" / BENCHMARKS[args.suite]
        if args.noise:
            source = ROOT / "data/noise" / args.noise
        tasks = json.loads((source / "tasks.json").read_text())
        if args.task:
            tasks = [task for task in tasks if task["task_id"] == args.task]
        if not tasks:
            parser.error(f"No tasks matched {args.task!r}.")
        transfer(args.output / "tasks.json", tasks)
        if args.suite == "synth":
            transfer(args.output / "tasks-synth.json", tasks)
        return

    source = ROOT / "data/native-tasks" / args.method / args.suite
    public = sorted((source / "public").glob("*.json"))
    if args.task:
        public = [path for path in public if path.stem == args.task]
    if not public:
        parser.error(f"No {args.method} tasks matched {args.suite}/{args.task or '*'}.")

    for path in public:
        transfer(args.output / "public-tasks" / path.name, json.loads(path.read_text()))
        scoring = source / "scoring" / path.name
        transfer(
            args.output / "private-evaluation-tasks" / path.name,
            json.loads(scoring.read_text()),
        )


if __name__ == "__main__":
    main()

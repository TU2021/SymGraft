"""Stage a fresh LSR-Synth BFGS run for an existing local vLLM server."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MODELS = {"qwen9b": 131072, "coder30b": 32768}
IMAGE = "symgraft/bfgs-tools:checked-20261203"


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def pins(paths):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def verify_container(env):
    # Exercise the same constrained container invocation used by the paper driver.
    payload = {"mode": "fit", "fit_method": "original",
               "code": "def equation(x, params):\n    return params[0] * x + params[1]",
               "fit_points": [[2 * x + 3, x] for x in range(8)]}
    command = [sys.executable, "-c",
               "import sys,json; from s1sr.executor import execute; "
               "print(json.dumps(execute(json.load(sys.stdin))))"]
    process = subprocess.run(command, env=dict(env, S1_SR_SANDBOX_IMAGE=IMAGE),
                             input=json.dumps(payload), capture_output=True, text=True, check=True)
    result = json.loads(process.stdout)
    mse = result.get("fit", {}).get("mse", math.inf)
    if not result.get("valid") or not math.isfinite(mse) or mse >= 1e-8:
        raise RuntimeError(f"Docker BFGS fit failed: {result}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New directory")
    parser.add_argument("--task", help="Single task ID, default all 129")
    parser.add_argument("--backbone", choices=MODELS, default="qwen9b")
    parser.add_argument("--model", type=Path, help="Local tokenizer/weights path, also the vLLM model ID")
    parser.add_argument("--port", type=int, default=33601, help="Dedicated localhost vLLM endpoint, max-num-seqs 32")
    parser.add_argument("--concurrency", type=int, choices=range(1, 130), metavar="1..129", default=1)
    parser.add_argument("--check-only", action="store_true", help="Validate manifest, imports, budget and fitter dispatch offline")
    args = parser.parse_args()
    model = args.model.resolve() if args.model else None
    julia = {}
    if not args.check_only:
        if not model or not model.is_dir():
            parser.error("--model must be a local model directory")
        for key in ("PYTHON_JULIAPKG_EXE", "PYTHON_JULIAPKG_PROJECT", "JULIA_DEPOT_PATH"):
            if not os.environ.get(key) or not Path(os.environ[key]).exists():
                parser.error(f"Set {key} to an existing path")
            julia[key] = str(Path(os.environ[key]).resolve())
        manifest = Path(julia["PYTHON_JULIAPKG_PROJECT"]) / "Manifest.toml"
        if not manifest.is_file():
            parser.error(f"Missing Julia manifest at {manifest}")
        with urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=10) as response:
            if str(model) not in [m["id"] for m in json.load(response)["data"]]:
                parser.error("Endpoint model ID must match the absolute --model path")
        subprocess.run(["docker", "image", "inspect", IMAGE], stdout=subprocess.DEVNULL, check=True)
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=False)
    resource = run / "resource"
    for name in ("leases/engine", "leases/fit", "leases/composition", "needs-action", "task-round-authorizations"):
        (resource / name).mkdir(parents=True, exist_ok=True)
    source = resource / "source"
    package = resource / "snapshot/s1sr"
    shutil.copytree(HERE / "source", source, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO / "src/s1sr", package, ignore=shutil.ignore_patterns("__pycache__"))
    for override in (HERE / "overrides").glob("*.py"):
        shutil.copy2(override, package / override.name)
    cmd = [sys.executable, str(REPO / "scripts/prepare_tasks.py"), "--suite", "synth", "--output", str(run)]
    subprocess.run(cmd + (["--task", args.task] if args.task else []), check=True)
    shutil.copy2(run / "tasks.json", resource / "tasks.json")
    shutil.copy2(REPO / "configs/tools.json", run / "tools.json")
    tasks = json.loads((run / "tasks.json").read_text())
    write(resource / "identity-registry.json", {"limit": args.concurrency, "identities": {
        "FULL:" + t["task_id"]: {"phase": "QUEUED", "rank": i} for i, t in enumerate(tasks)}})
    write(resource / "fleet-ready.json", [{"port": args.port, "maxseq": 32}])
    julia.update(JULIA_PKG_OFFLINE="true", PYTHON_JULIAPKG_OFFLINE="yes", JULIA_NUM_THREADS="1")
    write(resource / "julia-env.json", julia)
    sources = [*source.glob("*.py"), *package.glob("*.py"), *(REPO / "symgraft").glob("*.py"),
               run / "tools.json", run / "tasks.json", resource / "tasks.json", HERE / "preflight.py"]
    write(resource / "source-pins.json", pins(sources))
    write(source / "extension-pins.json", {Path(k).name: v for k, v in pins(source.glob("*.py")).items()})
    write(resource / "task-data-hashes.json", pins({Path(p) for t in tasks for p in
          (t["ground_truth"]["fit_path"], t["ground_truth"]["reward_path"], t["ood_path"])}))
    write(resource / "runtime-pins.json", pins([resource / "julia-env.json"] + ([] if args.check_only else [manifest])))
    env = dict(os.environ, SYMGRAFT_RUNTIME_ROOT=str(REPO), GR_RUN=str(run), GR_GROUP="FULL-BFGS",
               GR_VARIANT="shape", GR_REUSE_FLEET="1", GR_CONCURRENCY=str(args.concurrency),
               EVAL_BACKBONE=args.backbone, EVAL_SUITE="synth", ABLATION_ARM="FULL",
               ABLATION_CAMPAIGN=str(run), REPAIR_RESOURCE=str(resource), GR_EVAL_SERVED_MODEL=str(model or "fixture"),
               EVAL_FLEET=str(resource / "fleet-ready.json"), SR_G7_SHARED_ENGINE_LEASES=str(resource / "leases/engine"),
               FROZEN_JULIA_ENV_FILE=str(resource / "julia-env.json"), H_PRIVATE_PORTS=str(args.port),
               SR_PHYSICAL_CONTEXT=str(MODELS[args.backbone]), PYTHONPATH=os.pathsep.join(
                   map(str, [source, package.parent, REPO / "symgraft"])), **julia)
    subprocess.run([sys.executable, str(HERE / "preflight.py")], env=env, check=True)
    write(resource / "offline-tests.json", {"phase": "PASS", "task_count": len(tasks), "fitter": "original"})
    if not args.check_only:
        if shutil.disk_usage(run).free < 512 * 1024**3:
            parser.error("The paper driver requires 512 GiB free for new task admission")
        subprocess.run([sys.executable, "-c", "from pysr import PySRRegressor; from transformers import AutoTokenizer"], env=env, check=True)
        verify_container(env)
        subprocess.run([sys.executable, str(source / "driver.py")], env=env, check=True)


if __name__ == "__main__":
    main()

"""Run IGSR with the frozen SymGraft fitter and keep the native search budget."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import importlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import numpy as np

ROOT = Path.home() / "symgraft-20261203"
RUN = Path(__file__).resolve().parent
R = RUN / "resource"
BASE = ROOT / "runs/SymGraft-BFGS-only-Synth129-20261203"
DATA = ROOT / "data/native-tasks/igsr/synth"
ADAPTER = RUN / "adapter"
sys.path.insert(0, str(ADAPTER))

# Reuse the tested, strict model/port/tokenizer/GPU checks from the previous run.
launcher_path = ROOT / ".runtime/bfgs-preparation/bundle/supervise.py"
spec = importlib.util.spec_from_file_location("frozen_engine_launcher", launcher_path)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
launcher.RUN, launcher.RESOURCE = RUN, R
host = socket.gethostname()
backbone, model, tp, _, batch = launcher.MACHINE[host]
launcher.MACHINE[host] = (backbone, model, tp, 131072, batch)
CONCURRENCY = 64 if tp == 2 else 96
ENV = dict(os.environ, SYMGRAFT_RUNTIME_ROOT=str(ROOT), OPENBLAS_NUM_THREADS="1",
           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
           HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
           LITELLM_LOCAL_MODEL_COST_MAP="True", LITELLM_TELEMETRY="False")
save = launcher.save


def status(phase, **fields):
    save(R / "status.json", dict(phase=phase, time=time.time(), pid=os.getpid(),
                               backbone=backbone, **fields))


def stage():
    tasks = sorted((DATA / "public").glob("synth-*.json"))
    private = {p.stem: p for p in (DATA / "scoring").glob("synth-*.json")}
    assert len(tasks) == 129 and {p.stem for p in tasks} == set(private)
    dest = R / "tasks"
    dest.mkdir()
    for p in (dest / "public", dest / "private"):
        p.mkdir()

    def pin_file(item):
        if isinstance(item, dict):
            return {k: pin_file(v) for k, v in item.items()}
        if isinstance(item, list):
            return [pin_file(v) for v in item]
        if isinstance(item, str) and item.startswith("data/") and item.endswith(".npz"):
            file = ROOT / item
            assert file.is_file(), file
            return str(file)
        return item

    pins = launcher.read(BASE / "resource/task-data-hashes.json")
    for path, digest in pins.items():
        assert launcher.sha(Path(path)) == digest, path
    for public in tasks:
        row = launcher.read(public)
        assert set(row).isdisjoint(("ground_truth", "reward_path", "ood_path", "reference"))
        assert (ROOT / row["fit_path"]).as_posix() in pins
        save(dest / "public" / public.name, pin_file(row))
        save(dest / "private" / public.name, pin_file(launcher.read(private[public.stem])))

    # Two tokenizer-only shapes plus one synthetic generation per endpoint.
    old_task = launcher.read(BASE / "resource/tasks.json")[0]
    save(R / "tasks.json", [old_task])
    save(RUN / "tools.json", launcher.read(BASE / "tools.json"))
    from s1sr import worker
    frozen = Path(worker.__file__).resolve().parent
    expected = {
        "mixed_fit.py": "7ae6c064a3f9896545b5f47068d05197717fe1c85bde326e61df022f847daec2",
        "worker.py": "eecde18c11790080be217628d6c8f8d92f45dda1204b20de7a36a1f16fe0ae38",
        "parameter_roles.py": "0f73e30a4848f94e81a5e758ddfa50ffe164f18c73183a31bb5f227f0dea2808",
    }
    assert all(launcher.sha(frozen / f) == sha for f, sha in expected.items())
    save(R / "manifest.json", dict(task_count=len(tasks), responses_per_task=1000,
                                  method="IGSR with mixed fitting after native pruning",
                                  concurrency=CONCURRENCY, fitter_hashes=expected, data_files=len(pins)))
    return [p.stem for p in tasks]


def numerical_preflight():
    from igsr_mixed import install
    from omegaconf import OmegaConf
    method = importlib.import_module("igsr.method.igsr")
    x = np.linspace(-2., 2., 80)
    y = 2. * np.sin(1.7 * x) + .2 * x*x
    cfg = OmegaConf.create(dict(experiment=dict(optimization_method="linear",
                           fallback_ridge_small_alpha_for_stability=True)))
    a, v = {"x": x[::2]}, {"x": x[1::2]}
    ya, yv = {"y": y[::2]}, {"y": y[1::2]}
    terms = ["np.sin(1.25 * x)", "x ** 2"]
    original = method.train_and_evaluate(cfg, terms, a, ya, v, yv)[2]
    pilot = R / "numerical-fixture"
    pilot.mkdir()
    install(method, pilot)
    changed = method.train_and_evaluate(cfg, terms, a, ya, v, yv)[2]
    row = json.loads((pilot / "mixed-fit-audit.jsonl").read_text().splitlines()[-1])
    assert row["accepted"] and row["lifted_constants"] == 1 and changed < original * 1e-7, row
    assert any(route["route"] == "mixed_powell" for route in row["diagnostics"]["routes"])
    save(pilot / "proof.json", dict(phase="PASS", native_mse=original, mixed_mse=changed, terms=terms))


def run_task(task, port):
    path = RUN / "results" / task
    path.mkdir(parents=True)
    cmd = [sys.executable, "-u", str(ADAPTER / "igsr_task.py"), "--method", "IGSR",
           "--root", str(RUN), "--repo", str(RUN/"repo"), "--profile", "full",
           "--mixed-fit", "--response-limit", "1000", "--task", str(R/"tasks/public"/f"{task}.json"),
           "--out", str(path), "--api-base", f"http://127.0.0.1:{port}/v1", "--model", str(ROOT/"models"/model)]
    with (path / "driver.log").open("x") as log:
        child = subprocess.Popen(cmd, cwd=RUN, env=ENV, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT)
        import psutil
        save(path/"driver-launch.json", dict(pid=child.pid, uid=os.getuid(), port=port,
             created=psutil.Process(child.pid).create_time(), command=cmd))
        rc = child.wait()
        if rc:
            return dict(task=task, state="NEEDS_ACTION", exit_code=rc)
        budget = launcher.read(path/"response-budget.json")
        assert (path/"final.json").is_file() and budget["responses"] == 1000
        assert budget["inflight"] == budget["uncertain"] == 0
        scorer = [sys.executable, str(ADAPTER/"score_final.py"), "--final", str(path/"final.json"),
                  "--private-task", str(R/"tasks/private"/f"{task}.json"),
                  "--out", str(path/"score.json")]
        rc = subprocess.run(scorer, cwd=RUN, env=ENV, stdout=log, stderr=subprocess.STDOUT).returncode
        return dict(task=task, state="COMPLETE" if rc==0 else "NEEDS_ACTION", exit_code=rc)


def main():
    with (R / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status("PREFLIGHT")
        numerical_preflight()
        tasks = stage()
        attempt = R / "inference"
        attempt.mkdir()
        owned = []
        try:
            status("STARTING_OWNED_INFERENCE")
            launcher.engines(attempt, owned)
            fleet = launcher.read(R/"fleet-ready.json")
            status("RUNNING", tasks=len(tasks), concurrency=CONCURRENCY)
            failures = []
            with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool, (R/"tasks.jsonl").open("x") as ledger:
                futures = {pool.submit(run_task, task, fleet[i % len(fleet)]["port"]): task
                           for i, task in enumerate(tasks)}
                for future in as_completed(futures):
                    try:
                        row = future.result()
                    except Exception as error:
                        row = dict(task=futures[future], state="NEEDS_ACTION", error=repr(error))
                    ledger.write(json.dumps(row)+"\n")
                    ledger.flush()
                    if row["state"]!="COMPLETE":
                        failures.append(row)
            status("COMPLETE" if not failures else "NEEDS_ACTION", completed=len(tasks)-len(failures),
                   failures=failures)
        finally:
            for child in owned:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
            for child in owned:
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    if child.poll() is None:
                        os.killpg(child.pid, signal.SIGKILL)
                    child.wait()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        status("NEEDS_ACTION", error=repr(error))
        raise

"""Stage and launch fresh searches using frozen SymGraft and IGSR adapters."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback

import psutil

from launch_fleet import BOARDS, ROOT, RUN, http, save

BASE = ROOT / "runs"
SYM = BASE / "Qwen35-9B-Synth129-NoShape-Full-g0001-20261116"
TEMPLATE = SYM / "resource"
IGSR = {
    "coder30b": BASE / "igsr-response1000-g0003-20261011",
    "qwen9b": BASE / "igsr-qwen9b-synth-g0007-20261015",
}
LEVELS = ("0.001", "0.01", "0.1")
P = ROOT / "envs/train/bin/python"
IGSR_P = ROOT / "baselines/comparison-20261008/envs/IGSR/bin/python"
FROZEN = ("source-pins.json", "runtime-pins.json", "offline-tests.json")
SYM_FILES = ("driver.py", "module_arms.py", "no_d.py", "main_client.py",
             "tokenize_compat.py", "fixture.py")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def identity(p):
    proc = psutil.Process(p.pid)
    return dict(pid=proc.pid, uid=proc.uids().real, create_time=proc.create_time(),
                command=proc.cmdline(), host=socket.gethostname())


def spawn(cmd, folder, name, environment=None):
    with (folder / f"{name}.log").open("x") as log:
        p = subprocess.Popen(list(map(str, cmd)), cwd=folder, env=environment,
                             stdin=subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT, start_new_session=True)
    save(folder / f"{name}-launch.json", identity(p))
    return p


def staged_sym(host_dir, backbone, fleet, level, cap):
    source = RUN / f"noise-{level}"
    campaign = host_dir / f"noise-{level}" / "symgraft"
    admin = campaign / "resource"
    target = campaign / "arm-FULL"
    resource = target / "resource"
    for path in ("task-round-authorizations", "needs-action", "comparisons"):
        (resource / path).mkdir(parents=True)
    admin.mkdir()
    (admin / "leases").symlink_to(host_dir / "resource" / "numerical-leases")
    for filename in FROZEN:
        shutil.copyfile(TEMPLATE / filename, admin / filename)
    shutil.copyfile(SYM / "arm-FULL/tools.json", target / "tools.json")
    tasks_file = source / "symgraft-tasks.json"
    tasks = read(tasks_file)
    for folder in (target, resource):
        shutil.copyfile(tasks_file, folder / "tasks.json")
    proof = {r["task_id"]: r for r in read(RUN / "data-proof.json")["inputs"]}
    pins = {}
    for task in tasks:
        row = proof[task["task_id"]]
        truth = task["ground_truth"]
        pins.update({truth["fit_path"]: row["conditions"][level]["fit_sha256"],
                     truth["reward_path"]: row["id_sha256"], task["ood_path"]: row["ood_sha256"]})
    save(admin / "task-data-hashes.json", pins)
    save(admin / "fleet.json", fleet)
    save(admin / "identity-registry.json", dict(limit=cap, identities={
        f"FULL:{row['task_id']}": dict(rank=i, phase="QUEUED", suite="FULL")
        for i, row in enumerate(tasks)}))
    for filename in SYM_FILES:
        shutil.copyfile(TEMPLATE / filename, admin / filename)
    if backbone == "coder30b":
        client = admin / "main_client.py"
        original = client.read_text()
        old = 'if os.environ["EVAL_BACKBONE"] == "qwen9b":'
        assert original.count(old) == 1
        client.write_text(original.replace(old, 'if os.environ["EVAL_BACKBONE"] in {"qwen9b", "coder30b"}:'))
    save(admin / "extension-pins.json", {name: digest(admin / name) for name in SYM_FILES})
    env = read(SYM / "arm-FULL/resource/launch-environment.json")
    env["PYTHONPATH"] = env["PYTHONPATH"].replace(str(TEMPLATE), str(admin), 1)
    env.update(GR_RUN=str(target), REPAIR_RESOURCE=str(resource), SR_SEARCH_RUN=str(target),
               ABLATION_CAMPAIGN=str(campaign), GR_CONCURRENCY=str(cap),
               EVAL_BACKBONE=backbone, EVAL_FLEET=str(admin / "fleet.json"),
               GR_EVAL_SERVED_MODEL=fleet[0]["model"], TMPDIR=f"/tmp/sr-noise-{os.getuid()}",
               SR_G7_SHARED_ENGINE_LEASES=str(host_dir / "resource" / "engine-leases"))
    for key in ("source-pins.json", "runtime-pins.json"):
        for name, expected in read(admin / key).items():
            assert digest(Path(name)) == expected, name
    save(resource / "launch-environment.json", env)
    combined = dict(os.environ, **env)
    with (admin / "fixture.log").open("x") as log:
        subprocess.run([P, admin / "fixture.py"], cwd=admin, env=combined, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=180)
    return admin, combined


def staged_igsr(host_dir, backbone, fleet, level, relay_port):
    folder = host_dir / f"noise-{level}" / "igsr"
    original = IGSR[backbone]
    source = folder / "source"
    source.mkdir(parents=True)
    (folder / "repo").symlink_to(original / "repo")
    for p in (original / "source").glob("*.py"):
        shutil.copyfile(p, source / p.name)
    template = (IGSR["qwen9b"] / "source/relay.py").read_text()
    template = template[:template.index(" original_boundary={}")] + template[template.index(" ids={p.stem"):]
    lo = template.index("    if tid in original_boundary")
    hi = template.index("    with L:", lo)
    template = template[:lo] + template[hi:]
    old = "    index=(cid-1)%8;port=31001+index"
    assert template.count(old) == 1
    ports = [p["port"] for p in fleet]
    template = template.replace(old, f"    index=(cid-1)%{len(ports)};port={ports!r}[index]")
    template = template.replace("[threading.BoundedSemaphore(8)for _ in range(8)]",
                                f"[threading.BoundedSemaphore({min(p['maxseq'] for p in fleet)})for _ in range({len(ports)})]")
    if backbone == "coder30b":
        template = template.replace('models/Qwen3.5-9B"', 'models/Qwen3-Coder-30B-A3B-Instruct"')
        template = template.replace("    request['chat_template_kwargs']=dict(request.get('chat_template_kwargs')or{},enable_thinking=False)\n","")
    relay = source / "noise_relay.py"
    relay.write_text(template)
    compile(template, str(relay), "exec")
    pub = folder / "public-tasks"
    pub.mkdir()
    (pub / "synth").symlink_to(RUN / f"noise-{level}" / "igsr-public-tasks")
    score = folder / "private-evaluation-tasks"
    score.mkdir()
    public_tasks = sorted((pub / "synth").glob("*.json"))
    assert len(public_tasks) == 129
    clean_reference = {t["task_id"]: t for t in read(RUN / f"noise-{level}" / "symgraft-tasks.json")}
    for p in public_tasks:
        task = read(p)
        evaluation = read(original / "private-evaluation-tasks/synth" / p.name)
        reference = clean_reference[p.stem]
        for key in ("reward_path",):
            assert digest(Path(evaluation["ground_truth"][key])) == digest(Path(reference["ground_truth"][key])), p
        assert digest(Path(evaluation["ood_path"])) == digest(Path(reference["ood_path"])), p
        evaluation["ground_truth"]["fit_path"] = task["fit_path"]
        save(score / p.name, evaluation)
    save(folder / "source-pins.json", {p.name: digest(p) for p in source.glob("*.py")})
    return folder, public_tasks, relay_port


def run_igsr_task(folder, port, task):
    out = folder / "results" / task.stem
    out.mkdir(parents=True)
    source = folder / "source"
    environment = dict(os.environ, PYTHONPATH=str(source), CUDA_VISIBLE_DEVICES="",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       NUMEXPR_NUM_THREADS="1", SR_BASELINE_COST_MODE="aggregate")
    cmd = [IGSR_P, source / "igsr_task.py", "--method", "IGSR", "--root",
           ROOT / "baselines/comparison-20261008", "--task", task, "--out", out,
           "--profile", "full", "--relay-port", str(port)]
    p = spawn(cmd, out, "native", environment)
    rc = p.wait()
    if rc == 0:
        scorer = [P, source / "score_final.py", "--final", out / "final.json",
                  "--private-task", folder / "private-evaluation-tasks" / task.name,
                  "--out", out / "score.json"]
        rc = spawn(scorer, out, "scorer").wait() if (out / "final.json").is_file() else -1
    save(out / "status.json", dict(returncode=rc,
         phase="COMPLETE" if rc == 0 and (out / "score.json").is_file() else "NEEDS_ACTION_NO_AUTORETRY"))


def main():
    backbone, first_port, _ = BOARDS[socket.gethostname()]
    host_dir = RUN / backbone
    admin = host_dir / "resource"
    with (admin / "experiment.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (admin / "scientific-controller.json").exists()
        save(admin / "scientific-controller.json", identity(psutil.Process()))
        proof_path = admin / "fleet-ready.json"
        deadline = time.monotonic() + 720
        while not proof_path.exists() and time.monotonic() < deadline:
            time.sleep(5)
        fleet = read(proof_path)
        assert len(fleet) == 8
        for row in fleet:
            assert identity(psutil.Process(row["pid"])) == {
                k: row[k] for k in ("pid", "uid", "create_time", "command", "host")}
        (admin / "engine-leases").mkdir()
        for group in ("composition", "fit"):
            (admin / "numerical-leases" / group).mkdir(parents=True)
        cap = 16 if backbone == "coder30b" else 32
        sym = [staged_sym(host_dir, backbone, fleet[:4], level, cap) for level in LEVELS]
        igsr = [staged_igsr(host_dir, backbone, fleet[4:], level, first_port + 20 + i)
                for i, level in enumerate(LEVELS)]
        save(admin / "preflight.json", dict(phase="PASS", levels=LEVELS, new_tasks=774,
             symgraft_ports=[row["port"] for row in fleet[:4]],
             igsr_ports=[row["port"] for row in fleet[4:]], symgraft_cap_per_level=cap,
             igsr_cap=48, controllers_started=False))
        relays = [spawn([P, folder/"source/noise_relay.py", "--run", folder, "--port", port],
                        folder, "relay") for folder, _, port in igsr]
        deadline = time.monotonic() + 25
        for relay, (_, _, port) in zip(relays, igsr):
            while time.monotonic() < deadline:
                assert relay.poll() is None
                try:
                    assert http(port, "health")["model"] == fleet[0]["model"]
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError(f"Relay on {port} did not reach readiness.")
        drivers = [spawn([P, "-u", resource/"driver.py"], resource, "driver", env)
                   for resource, env in sym]
        save(admin / "experiment-status.json", dict(phase="SCIENTIFIC_DRIVERS_STARTED_WAIT_ACTUAL",
                                                     symgraft_pids=[p.pid for p in drivers]))
        work = [(folder, port, task) for row in zip(*(tasks for _, tasks, _ in igsr))
                for (folder, _, port), task in zip(igsr, row)]
        with ThreadPoolExecutor(max_workers=48) as pool:
            futures = [pool.submit(run_igsr_task, *job) for job in work]
            for future in futures:
                future.result()
        save(admin / "experiment-status.json", dict(phase="IGSR_ATTEMPTS_SETTLED_AUDIT_PENDING",
             symgraft_pids=[p.pid for p in drivers], requires_saved_outcome_audit=True))


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        backbone = BOARDS[socket.gethostname()][0]
        save(RUN / backbone / "resource/controller-error.json",
             dict(epoch=time.time(), traceback=traceback.format_exc(), no_automatic_retry=True))
        raise

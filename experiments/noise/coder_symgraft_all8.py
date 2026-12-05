"""Transfer finished IGSR GPUs to the existing g0002 SymGraft study."""
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import sqlite3
import subprocess
import time
import traceback
import urllib.error
import urllib.request
from contextlib import ExitStack

import psutil

from launch_experiment import LEVELS, P, digest, identity, read, spawn
from launch_fleet import RUN, http, probe, save

HOST = "szgx-c21u03-r5500g5-a800-02"
BACKBONE = RUN / "coder30b"
ADMIN = BACKBONE / "resource"
CHANGE = ADMIN / "symgraft-all8-20261120"
LOGICAL_PER_LEVEL = 40
MAXSEQ = 12


def status(phase, **fields):
    save(CHANGE / "status.json", dict(phase=phase, epoch=time.time(), **fields))


def exact(row):
    p = psutil.Process(row["pid"])
    assert identity(p) == {k: row[k] for k in ("pid", "uid", "create_time", "command", "host")}
    assert p.uids().real == os.getuid()
    return p


def ledger(run):
    with sqlite3.connect((run / "request-ledger.sqlite3").as_uri() + "?mode=ro", uri=True) as db:
        return dict(db.execute("select phase,count(*) from calls group by phase"))


def folders(level):
    c = BACKBONE / f"noise-{level}" / "symgraft"
    return c / "resource", c / "arm-FULL"


def gpu_workers():
    maps = {uuid.strip(): int(index) for index, uuid in
            (line.split(",") for line in probe(
                ["--query-gpu=index,uuid", "--format=csv,noheader,nounits"]).splitlines())}
    rows = probe(["--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"])
    return [(maps[uuid.strip()], int(pid)) for uuid, pid in
            (line.split(",") for line in rows.splitlines())]


def metrics(port):
    url = f"http://127.0.0.1:{port}/metrics"
    with urllib.request.urlopen(url, timeout=10) as r:
        rows = r.read().decode().splitlines()
    return [float(next(row.rsplit(" ", 1)[1] for row in rows if row.startswith(f"vllm:{key}{{")))
            for key in ("num_requests_running", "num_requests_waiting", "generation_tokens_total")]


def drain():
    old = {level: read(folders(level)[0] / "driver-launch.json") for level in LEVELS}
    for level, row in old.items():
        resource, run = folders(level)
        exact(row)
        assert not list((run / "resource/needs-action").glob("*.json"))
        q = read(resource / "identity-registry.json")
        assert not any(r["phase"] == "ISOLATED" for r in q["identities"].values())
        assert not ledger(run).get("UNCERTAIN", 0)
    save(CHANGE / "old-drivers.json", old)
    for level in LEVELS:
        _, run = folders(level)
        gate = run / "resource/task-round-authorizations"
        gate.rename(CHANGE / f"parked-{level}")
    status("DRAINING_ADMITTED_ROUNDS")
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        counts = {}
        for level, ident in old.items():
            resource, run = folders(level)
            identities = read(resource / "identity-registry.json")["identities"].values()
            pending = sum(r["phase"] == "ACTIVE" for r in identities)
            if not psutil.pid_exists(ident["pid"]):
                assert pending == 0
            else:
                exact(ident)
            counts[level] = {"active": pending, "sql": ledger(run)}
        status("DRAINING_ADMITTED_ROUNDS", counts=counts)
        if all(d["active"] == 0 and d["sql"].get("RESERVED", 0) == 0 for d in counts.values()):
            break
        time.sleep(3)
    else:
        raise RuntimeError("Drain did not reach zero active tasks.")
    assert all(d["sql"].get("UNCERTAIN", 0) == 0 for d in counts.values()), counts
    time.sleep(3)  # Allow the guarded driver to persist its final gate marker.
    prepared = {}
    for level in LEVELS:
        resource, run = folders(level)
        registry = read(resource / "identity-registry.json")
        proof = {}
        markers = {p.stem: p for p in (run / "resource/needs-action").glob("*.json")}
        isolates = {key.split(":", 1)[1] for key, row in registry["identities"].items()
                    if row["phase"] == "ISOLATED"}
        assert set(markers) == isolates, (level, set(markers) ^ isolates)
        for task, marker in markers.items():
            assert read(marker)["error"].startswith("FileNotFoundError("), str(marker)
            home = run / "synth/FULL" / task
            state = read(home / "state.json") if (home / "state.json").exists() else {"round": 0, "stopped": False}
            assert not state["stopped"] and state["round"] < 40, task
            number = state["round"] + 1
            nxt = home / f"round-{number:02d}"
            assert nxt.is_dir() and not list(nxt.iterdir()), str(nxt)
            assert not (CHANGE / f"parked-{level}" / f"{task}-round-{number:02d}.json").exists()
            proof[task] = dict(next_round=number, file=str(marker))
            registry["identities"]["FULL:" + task]["phase"] = "QUEUED"
        for key, row in registry["identities"].items():
            if row["phase"] == "COMPLETE":
                state = read(run / "synth/FULL" / key.split(":")[1] / "state.json")
                assert state["round"] == row["round"] and (state["stopped"] or state["round"] == 40)
        files = {str(p): digest(p) for p in (run / "synth").glob("**/*") if p.is_file()
                 and p.name in ("summary.json", "state.json", "native-trajectory-budget-check.json")}
        files.update({str(p): digest(p) for p in run.glob("wire-*.jsonl")})
        prepared[level] = (registry, proof, files)
    return old, prepared


def wait_inactive(process, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if process.status() == psutil.STATUS_ZOMBIE:
                return
        except psutil.NoSuchProcess:
            return
        time.sleep(0.25)
    raise RuntimeError(f"Exact retired process still active: {process.pid}")


def stop_drained_drivers(old):
    # No numerical or episode lease may be held after the completed boundary.
    with ExitStack() as held:
        for path in ADMIN.glob("numerical-leases/*/*.lock"):
            fd = held.enter_context(path.open("r"))
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for level, row in old.items():
            if not psutil.pid_exists(row["pid"]):
                continue
            parent = exact(row)
            children = [(identity(p), p) for p in parent.children(recursive=True)]
            parent.send_signal(signal.SIGTERM)
            wait_inactive(parent, 20)
            for readback, child in children:
                try:
                    if child.status() != psutil.STATUS_ZOMBIE and identity(child) == readback:
                        child.send_signal(signal.SIGTERM)
                except psutil.NoSuchProcess:
                    pass
    save(CHANGE / "old-drivers-drained.json", dict(epoch=time.time(), old=old))


def igsr_completion():
    assert read(ADMIN / "experiment-status.json")["phase"] == "IGSR_ATTEMPTS_SETTLED_AUDIT_PENDING"
    proof = {}
    relays = []
    for level in LEVELS:
        folder = BACKBONE / f"noise-{level}/igsr"
        results = folder / "results"
        paths = sorted(results.glob("synth-*"))
        assert [p.name for p in paths] == [f"synth-{i:04d}" for i in range(129)]
        counts = Counter()
        reserved, returned = set(), set()
        with (folder / "transport-ledger.jsonl").open() as f:
            for ln in f:
                row = json.loads(ln)
                counts[row["phase"]] += 1
                key = (row["task_id"], row["call_id"])
                if row["phase"] == "RESERVED":
                    assert key not in reserved
                    reserved.add(key)
                elif row["phase"] == "RETURNED":
                    assert key not in returned
                    returned.add(key)
        assert reserved == returned and counts.get("UNCERTAIN", 0) == 0
        native = Counter()
        valid = 0
        for p in paths:
            r = read(p / "status.json")
            assert r["phase"] == "COMPLETE" and r["returncode"] == 0, p
            assert (p / "final.json").is_file()
            valid += bool(read(p / "score.json")["valid"])
            budget = read(p / "response-budget.json")
            assert budget["inflight"] == budget["uncertain"] == 0
            assert 0 < budget["responses"] <= 1000 and budget["charged"] == budget["responses"]
            native[p.name] = budget["responses"]
        assert native == Counter(task for task, _ in returned)
        row = read(folder / "relay-launch.json")
        exact(row)
        relays.append(row)
        proof[level] = dict(completed=129, valid=valid, returned=len(returned), inflight=0,
                            reserved_ids_equal_returned_ids=True, native_counts_match=True)
    save(CHANGE / "igsr-completion-and-model-counts.json", proof)
    return relays


def transfer_four(relays):
    old = read(ADMIN / "fleet-ready.json")
    owners = [exact(row) for row in old[4:]]
    for p, row in zip(owners, old[4:]):
        pids = {pid for gpu, pid in gpu_workers() if gpu == row["gpu"]}
        assert pids and pids <= {q.pid for q in p.children(recursive=True)}
    initial = [metrics(row["port"]) for row in old[4:]]
    time.sleep(10)
    assert initial == [metrics(row["port"]) for row in old[4:]]
    assert all(rec[:2] == [0, 0] for rec in initial)
    save(CHANGE / "engine-idle-proof.json", dict(old_fleet=old, samples=initial))
    for row in relays:
        exact(row).send_signal(signal.SIGTERM)
    for p, row in zip(owners, old[4:]):
        exact(row).send_signal(signal.SIGTERM)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline and any(i >= 4 for i, _ in gpu_workers()):
        time.sleep(2)
    assert not any(i >= 4 for i, _ in gpu_workers())
    for p in owners:
        wait_inactive(p, 30)
    updated = []
    for row in old[4:]:
        cmd = row["command"].copy()
        cmd[cmd.index("--max-num-seqs") + 1] = str(MAXSEQ)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=row["cuda"], HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1",
                   TMPDIR=f"/tmp/sr-noise-{os.getuid()}",
                   PATH=str(Path(cmd[0]).parent) + os.pathsep + os.environ["PATH"])
        p = spawn(cmd, CHANGE, f"engine-{row['port']}", env)
        updated.append(dict(row, **identity(p), maxseq=MAXSEQ))
        save(CHANGE / "new-engine-launches.json", updated)
    deadline = time.monotonic() + 900
    pending = updated.copy()
    while pending and time.monotonic() < deadline:
        for row in pending[:]:
            p = exact(row)
            try:
                (model,) = http(row["port"], "v1/models")["data"]
            except (OSError, urllib.error.HTTPError):
                continue
            assert model["id"] == row["model"] and model["max_model_len"] == row["context"]
            tokens = http(row["port"], "tokenize", dict(model=row["model"],
                          messages=[{"role": "user", "content": "Tokenizer verification."}],
                          add_generation_prompt=True))
            assert tokens["tokens"] == row["preflight_tokens"]
            workers = {pid for gpu, pid in gpu_workers() if gpu == row["gpu"]}
            assert workers and workers <= {q.pid for q in p.children(recursive=True)}
            pending.remove(row)
        if pending:
            time.sleep(3)
    assert not pending, pending
    for row in old[:4]:
        exact(row)
    fleet = old[:4] + updated
    save(CHANGE / "fleet-ready.json", fleet)
    save(ADMIN / "fleet-ready.json", fleet)
    return fleet


def resume(prepared, fleet):
    for level, (registry, markers, pins) in prepared.items():
        resource, run = folders(level)
        for path, expected in pins.items():
            assert digest(Path(path)) == expected, path
        assert not ledger(run).get("RESERVED", 0) and not ledger(run).get("UNCERTAIN", 0)
        archive = CHANGE / f"archived-{level}"
        archive.mkdir()
        save(archive / "zero-call-gates.json", markers)
        for task in markers:
            path = run / "resource/needs-action" / f"{task}.json"
            path.rename(archive / path.name)
        (CHANGE / f"parked-{level}").rename(run / "resource/task-round-authorizations")
        for path in (resource / "driver-launch.json", resource / "driver.log", resource / "identity-registry.json",
                     run / "resource/resource-isolated-tasks.json"):
            if path.exists():
                path.rename(archive / path.name)
        save(resource / "fleet.json", fleet)
        save(resource / "identity-registry.json", dict(registry, limit=LOGICAL_PER_LEVEL))
        old_env = read(run / "resource/launch-environment.json")
        save(archive / "launch-environment.json", old_env)
        env = dict(old_env, GR_CONCURRENCY=str(LOGICAL_PER_LEVEL))
        save(run / "resource/launch-environment.json", env)
        spawn([P, "-u", resource / "driver.py"], resource, "driver", dict(os.environ, **env))
    status("CONTINUATION_DRIVERS_LAUNCHED_WAIT_ACTUAL", logical_per_level=LOGICAL_PER_LEVEL,
           engine_maxseq=MAXSEQ, levels=LEVELS)


def main():
    assert socket.gethostname() == HOST
    CHANGE.mkdir(exist_ok=False)
    save(CHANGE / "controller.json", identity(psutil.Process()))
    relays = igsr_completion()
    status("TRANSFERRING_IDLE_IGSR_GPUS_EXISTING_SYMGRAFT_CONTINUES")
    fleet = transfer_four(relays)
    old, prepared = drain()
    save(CHANGE / "saved-prefix-proof.json", {level: row[2] for level, row in prepared.items()})
    status("PROVED_DRAINED_STOPPING_EXACT_CONTROL_OWNERS")
    stop_drained_drivers(old)
    resume(prepared, fleet)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        if CHANGE.exists():
            status("NEEDS_ACTION_NO_AUTORETRY", traceback=traceback.format_exc())
        raise

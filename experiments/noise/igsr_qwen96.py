"""Expand g0003 IGSR admission without interrupting existing native children."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import fcntl
import os
import signal
import socket
import subprocess
import tempfile
import time
import traceback

import psutil

from launch_experiment import LEVELS, P, identity, read, run_igsr_task, spawn
from launch_fleet import RUN, http, save

HOST = "szgx-c20u14-r5500g5-a800-03"
ROOT = RUN / "qwen9b"
CHANGE = ROOT / "resource/igsr-parallel96-20261119"
CAP = 96


def exit_code(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
    return os.waitstatus_to_exitcode(int(fields[49])) if fields[0] == "Z" else None


def alive(meta):
    p = psutil.Process(meta["pid"])
    assert identity(p) == meta, meta["pid"]
    return p


def validate_children(owner):
    declared = {}
    queued = []
    for index, level in enumerate(LEVELS):
        folder = ROOT / f"noise-{level}" / "igsr"
        port = 33221 + index
        relay = alive(read(folder / "relay-launch.json"))
        assert relay.ppid() == owner.pid
        assert http(port, "health")["pid"] == relay.pid
        sym = ROOT / f"noise-{level}" / "symgraft/resource/driver-launch.json"
        assert alive(read(sym)).ppid() == owner.pid
        for task in sorted((folder / "public-tasks/synth").glob("*.json")):
            out = folder / "results" / task.stem
            if not out.exists():
                queued.append((folder, port, task))
                continue
            if (out / "status.json").exists():
                assert read(out / "status.json")["phase"] == "COMPLETE", str(out)
                assert (out / "score.json").exists(), str(out)
                continue
            meta = read(out / "native-launch.json")
            proc = alive(meta)
            assert proc.ppid() == owner.pid
            assert str(task) in meta["command"] and str(out) in meta["command"]
            assert proc.pid not in declared
            declared[proc.pid] = dict(meta=meta, out=str(out), task=str(task), folder=str(folder))
    assert len(declared) == 48, len(declared)
    children = {p.pid for p in owner.children()}
    sidecars = {read(ROOT / f"noise-{level}/igsr/relay-launch.json")["pid"] for level in LEVELS}
    sidecars.update(read(ROOT / f"noise-{level}/symgraft/resource/driver-launch.json")["pid"]
                    for level in LEVELS)
    assert children == set(declared) | sidecars, (children, set(declared) | sidecars)
    return declared, queued


def record_adopted(row, rc):
    out, folder = Path(row["out"]), Path(row["folder"])
    task = Path(row["task"])
    if rc == 0 and (out / "final.json").is_file():
        cmd = [P, folder / "source/score_final.py", "--final", out / "final.json",
               "--private-task", folder / "private-evaluation-tasks" / task.name,
               "--out", out / "score.json"]
        rc = spawn(cmd, out, "scorer").wait()
    save(out / "status.json", dict(returncode=rc,
         phase="COMPLETE" if rc == 0 and (out / "score.json").is_file() else
         "NEEDS_ACTION_NO_AUTORETRY", adopted_native=True))


def fixture():
    # Parent must retain the raw child wait status and children must survive parent stop.
    holder = subprocess.Popen([P, "-u", "-c",
        "import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(1); raise SystemExit(7)']); print(p.pid,flush=True); time.sleep(30)"],
        stdout=subprocess.PIPE)
    try:
        child = int(holder.stdout.readline())
        holder.send_signal(signal.SIGSTOP)
        deadline = time.monotonic() + 7
        while time.monotonic() < deadline:
            assert holder.poll() is None
            rc = exit_code(child)
            if rc is not None:
                assert rc == 7
                break
            time.sleep(.05)
        else:
            raise RuntimeError("Expected saved native wait status.")
    finally:
        holder.kill()
        holder.wait()


def main():
    assert socket.gethostname() == HOST
    fixture()
    CHANGE.mkdir(exist_ok=False)
    save(CHANGE / "controller.json", identity(psutil.Process()))
    with (CHANGE / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old = read(ROOT / "resource/scientific-controller.json")
        owner = alive(old)
        validate_children(owner)
        owner.send_signal(signal.SIGSTOP)
        committed = False
        try:
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline and owner.status() != psutil.STATUS_STOPPED:
                time.sleep(.02)
            assert owner.status() == psutil.STATUS_STOPPED
            adopted, queued = validate_children(owner)
            by_level = [sum(f.name == "igsr" and f.parent.name == f"noise-{level}"
                            for f, _, _ in queued) for level in LEVELS]
            assert len(queued) == sum(by_level) and len(queued) + len(adopted) == 387
            queued.sort(key=lambda job: (job[2].stem, job[0].parent.name))
            save(CHANGE / "handoff.json", dict(old_owner=old, adopted=adopted, never_admitted=len(queued),
                                               cap=CAP, old_owner_intentionally_frozen=True,
                                               zero_science_kernel_wait_test="PASS"))
            committed = True
        finally:
            if not committed:
                alive(old).send_signal(signal.SIGCONT)

        total_new = len(queued)
        finished = 0
        retired = False
        with ThreadPoolExecutor(max_workers=CAP) as pool:
            running = set()
            while adopted or queued or running:
                for pid, row in list(adopted.items()):
                    rc = exit_code(pid)
                    if rc is None:
                        continue
                    save(CHANGE / f"native-exit-{pid}.json",
                         dict(identity=row["meta"], native_exit_code=rc, epoch=time.time()))
                    running.add(pool.submit(record_adopted, row, rc))
                    adopted.pop(pid)
                if not adopted and not retired:
                    owner = alive(old)
                    assert owner.status() == psutil.STATUS_STOPPED
                    owner.send_signal(signal.SIGKILL)
                    save(CHANGE / "retired-frozen-owner.json",
                         dict(epoch=time.time(), old_owner=old, all_original_exit_statuses_saved=True,
                              native_children_signalled=False))
                    retired = True
                for work in list(running):
                    if work.done():
                        work.result()
                        running.remove(work)
                        finished += 1
                while queued and len(adopted) + len(running) < CAP:
                    running.add(pool.submit(run_igsr_task, *queued.pop(0)))
                save(CHANGE / "status.json", dict(
                    phase="RUNNING", updated_epoch=time.time(), cap=CAP, adopted_live=len(adopted),
                    active_threads=len(running), never_launched=len(queued), finished_handlers=finished,
                    original_queued=total_new, old_owner_retired=retired))
                time.sleep(2)
        save(CHANGE / "status.json", dict(phase="SETTLED_AUDIT_PENDING", cap=CAP, finished=finished))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--fixture-only", action="store_true")
    args = cli.parse_args()
    if args.fixture_only:
        fixture()
        print("PASS")
    else:
        try:
            main()
        except BaseException:
            log = CHANGE.parent / "igsr-parallel96-error.json"
            save(log, dict(epoch=time.time(), traceback=traceback.format_exc()))
            raise

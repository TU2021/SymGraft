"""Launch the approved base-model fleet on the exclusively idle target node."""
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_RUNTIME_ROOT = str(_release_os.environ.get("SYMGRAFT_RUNTIME_ROOT", _ReleasePath(__file__).resolve().parents[2]))
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request

import psutil

ROOT = Path(("@SYMGRAFT_RUNTIME_ROOT@".replace("@SYMGRAFT_RUNTIME_ROOT@", _RELEASE_RUNTIME_ROOT)))
RUN = ROOT / "runs/LSR-Synth-target-noise-20261119"
BOARDS = {
    "szgx-c21u03-r5500g5-a800-02": ("coder30b", 33101, ROOT / "runs/coder-synth-baselines-g0001-20261019/engine-launch.json"),
    "szgx-c20u14-r5500g5-a800-03": ("qwen9b", 33201, ROOT / "runs/Qwen35-9B-Synth129-NoShape-Full-g0001-20261116/resource/fleet-ready.json"),
}


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def probe(command):
    return subprocess.check_output(["nvidia-smi", *command], text=True).strip()


def http(port, route, payload=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{route}",
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as response:
        return json.load(response)


def main():
    host, first_port, template = BOARDS[socket.gethostname()]
    folder = RUN / host / "resource"
    folder.mkdir(parents=True, exist_ok=False)
    assert shutil.disk_usage(RUN).free >= 512 * 1024**3
    runtime = Path(f"/tmp/sr-noise-{os.getuid()}")
    runtime.mkdir(mode=0o700, exist_ok=True)
    assert runtime.stat().st_uid == os.getuid()
    ports = range(first_port, first_port + 8)
    idle = []
    for iteration in range(2):
        gpu = probe(["--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits"])
        compute = probe(["--query-compute-apps=pid", "--format=csv,noheader,nounits"])
        assert not compute and len(gpu.splitlines()) == 8
        assert all(tuple(map(int, row.split(",")))[1:] == (0, 0) for row in gpu.splitlines()), gpu
        for port in ports:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))
        idle.append({"epoch": time.time(), "gpu": gpu, "compute": compute})
        if iteration == 0:
            time.sleep(5)
    save(folder / "gpu-idle-proof.json", idle)
    save(folder / "controller-identity.json", {"pid": os.getpid(), "host": socket.gethostname(),
         "uid": os.getuid(), "create_time": psutil.Process().create_time(), "command": psutil.Process().cmdline()})
    command = json.loads(template.read_text())[0]["command"]
    expected_model = command[command.index("--model") + 1]
    expected_context = int(command[command.index("--max-model-len") + 1])
    fleet = []
    for gpu, port in enumerate(ports):
        cmd = command.copy()
        cmd[cmd.index("--port") + 1] = str(port)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1", TMPDIR=str(runtime),
                   PATH=str(Path(cmd[0]).parent) + os.pathsep + os.environ["PATH"])
        with (folder / f"engine-{port}.log").open("x") as log:
            p = subprocess.Popen(cmd, env=env, cwd=folder, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        fleet.append(dict(pid=p.pid, create_time=psutil.Process(p.pid).create_time(),
                          command=cmd, host=socket.gethostname(), uid=os.getuid(),
                          cuda=str(gpu), gpu=gpu, port=port, model=expected_model,
                          context=expected_context, maxseq=int(cmd[cmd.index("--max-num-seqs") + 1])))
        save(folder / "engine-launches.json", fleet)
    deadline = time.monotonic() + 720
    remaining = list(fleet)
    while remaining and time.monotonic() < deadline:
        for row in remaining[:]:
            p = psutil.Process(row["pid"])
            assert p.uids().real == os.getuid() and abs(p.create_time() - row["create_time"]) < 0.05
            assert p.status() != psutil.STATUS_ZOMBIE and p.cmdline() == row["command"]
            assert p.environ()["CUDA_VISIBLE_DEVICES"] == row["cuda"]
            try:
                model, = http(row["port"], "v1/models")["data"]
            except (OSError, urllib.error.HTTPError):
                continue
            assert model["id"] == expected_model and model["max_model_len"] == expected_context
            tok = http(row["port"], "tokenize", dict(model=expected_model,
                       messages=[{"role": "user", "content": "Tokenizer verification."}],
                       add_generation_prompt=True))
            assert tok["max_model_len"] == expected_context
            row["preflight_tokens"] = tok["tokens"]
            remaining.remove(row)
        if remaining:
            time.sleep(3)
    assert not remaining, remaining
    assert all(row["preflight_tokens"] == fleet[0]["preflight_tokens"] for row in fleet)
    save(folder / "fleet-ready.json", fleet)


if __name__ == "__main__":
    main()

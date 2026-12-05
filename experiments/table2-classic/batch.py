"""Run one frozen method on the 129 Table II tasks. Completed tasks are resumable."""
import argparse
import csv
import fcntl
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

base = Path(__file__).resolve().parent
os.chdir(base)
root = Path.home() / "symgraft-20261203"
parser = argparse.ArgumentParser()
parser.add_argument("method")
parser.add_argument("workers", type=int)
args = parser.parse_args()
lock = open(args.method + ".lock", "a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
manifest = json.loads((root/"data/benchmarks/LSR-Synth/tasks.json").read_text())
assert len({x["task_id"] for x in manifest}) == len(manifest) == 129
method = args.method
logs = Path("logs") / method
logs.mkdir(parents=True, exist_ok=True)

def run(row):
    task = row["task_id"]
    with (logs / (task + ".log")).open("ab") as out:
        result = subprocess.run(["bash","task.sh",method,task],stdout=out,stderr=subprocess.STDOUT)
    print(task,result.returncode,flush=True)
    return result.returncode

with ThreadPoolExecutor(args.workers) as pool:
    status = list(pool.map(run,manifest))
if any(status):
    raise SystemExit("Incomplete tasks; inspect logs before aggregation")
fields = []
for split in ("test","ood_test"):
    domains = sorted(set(x["source"] for x in manifest))+["Overall"] if split=="test" else ["Overall"]
    for domain in domains:
        records = [json.loads((Path("results")/method/x["task_id"]/"result.json").read_text())["scores"][split]
                   for x in manifest if domain=="Overall" or x["source"]==domain]
        for tol in ("0.01","0.001"):
            fields.append(dict(method=method,split=split,domain=domain,tolerance=tol,n_tasks=len(records),
                    accuracy=100*mean(r[tol]["passed"]/r[tol]["n"] for r in records),
                    all_points=sum(r[tol]["all"] for r in records)))
with open(method+"-table-II.csv","w") as f:
    writer=csv.DictWriter(f,fieldnames=fields[0]);writer.writeheader();writer.writerows(fields)

"""Collect completed Table II runs, independently re-score the archived predictions, and write the PySR and LAS-GP rows."""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np

from run import archived_scores

project = Path(__file__).resolve().parents[2]

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path, help="Directory containing per-method results")
parser.add_argument("--source", action="append", default=[], metavar="METHOD=RSYNC_PATH",
                    help="Optionally synchronize this method from an existing local or remote results directory")
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
data = project / "data/benchmarks/LSR-Synth"
tasks = json.loads((data / "tasks.json").read_text())
domains = ["lsr_synth/chem_react", "lsr_synth/matsci", "lsr_synth/phys_osc","lsr_synth/bio_pop_growth"]
rows = []
sources = dict(item.split("=", 1) for item in args.source)
for name, method in [("PySR","pysr"),("LAS-GP","lasgp")]:
    if method in sources:
        subprocess.run(["rsync","-az","--include=*/","--include=result.json","--include=predictions.npz","--exclude=*",
                        sources[method].rstrip("/")+"/", str(out/method)+"/"],check=True)
    records = []
    for task in tasks:
        tid = task["task_id"]
        location = out / method / tid
        entry = json.loads((location/"result.json").read_text())
        assert (entry["task"],entry["method"],entry["seed"],entry["budget_seconds"]) == (tid,method,42,1800)
        entry["scores"] = archived_scores(location, data / tid, entry)
        records.append((task["source"],entry))
    assert len(records)==129
    cells = []
    for split, domain in [("test",v) for v in domains]+[("test",None),("ood_test",None)]:
        for tol in ("0.01","0.001"):
            scores = [r["scores"][split][tol] for d,r in records if domain in (None,d)]
            cells.append(f"{100*np.mean([s['passed']/s['n'] for s in scores]):.1f} ({sum(s['all'] for s in scores)})")
    rows.append([name,*cells])
with (out/"Table-II-classical.csv").open("w") as f:
    w=csv.writer(f)
    w.writerow(["Method",*[f"{label} {t}" for label in ("Chemistry ID","Material ID","Physics ID","Biology ID","Overall ID","Overall OOD") for t in ("0.01","0.001")]])
    w.writerows(rows)
print(out/"Table-II-classical.csv")

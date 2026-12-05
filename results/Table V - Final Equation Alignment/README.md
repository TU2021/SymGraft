# Table V · Final equation alignment

Run the following command from the repository root with Python 3.9 or later. It prints Table V as CSV and checks the rounded manuscript values and full-precision summary.

```sh
python3 "results/Table V - Final Equation Alignment/reproduce.py" --check
```

- `task_scores.csv` has one row per backbone, method and task. The 2,322 records cover 129 LSR-Synth tasks, two backbones and nine methods. Each row gives the reference ID, replay and term-matching status, three split errors, term counts, precision, recall, operation count and the verified symbolic translation when available.
- `summary.csv` contains the 18 full-precision aggregates, including the count of unavailable replays per method and backbone.
- `table.csv` contains the same model–method pairs at manuscript precision. The count beside the All Splits percentage in the paper has its own CSV column.

A task passes All Splits when ID, OOD and diagnostic NMSE each fall at or below 1e-6. Diagnostic NMSE is the median over all 129 tasks. Term precision and recall are task averages of the matched fraction of candidate and reference terms, respectively. A replayable output with an unverified term decomposition retains its numerical scores and receives zero for both term metrics. An unavailable replay receives infinite NMSE and zero term scores. Median Ops uses the recorded SymPy operation count for each verified symbolic translation before term expansion.

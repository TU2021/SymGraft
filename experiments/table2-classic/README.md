# Classical SR runs

Table S2 uses the seed-42 row from the SR-Scientist-configured PySR campaign below and the seed-42 LAS-GP run. The original PySR preset is a separate comparison.

These runs use the 129 LSR-Synth tasks in data/benchmarks/LSR-Synth, seed 42, one CPU worker per fit, and the existing results/score_predictions.py scorer. The first column of each points array is the target. Only train.npz is passed to fit. The same fitted model supplies test and ood_test predictions.

- PySR 2.6.2 on g0001 uses the existing Julia 1.11.7 environment, serial deterministic search, arithmetic and six unary operators. The final expression minimizes loss on the fitting set among its hall-of-fame entries.
- LAS-GP on g0001 uses LASGPLearner from the author's EvolutionaryForest repository at commit d3214277003ebd0c0ce2cfc0b7ac5fb38024abfe. The formal run keeps its 200-individual, 100-generation, 10-gene configuration and native operators. Only the seed, CPU worker count and time limit are passed to that configuration.

Each solver receives a 1,800-second search ceiling. Native generation or evaluation caps may finish earlier. A solver that checks its deadline at a generation boundary can finish later. Process startup, imports, Julia compilation, serialization and scoring have separate overhead. The budget is shared by these classical runs and makes no assumption about LLM serving costs.

On each machine, task.sh, batch.py and run.py live in ~/symgraft-20261203/runs/table2-classic-seed42/. Each formal task writes its final equation, per-split predictions, score counts and fit timing to results/<method>/<task>/. Shortened smoke runs live in pilot/. The batch script locks each method queue, skips completed tasks on restart, and writes a method-level CSV after all tasks succeed. From the local source checkout, collect.py OUTPUT_DIR collects and verifies the final predictions and generates Table-II-classical.csv in manuscript column order. The per-method environment listings are archived with the runners.

## PySR with the SR-Scientist appendix settings

The independent `table2-pysr-srscientist-20261203` campaign uses the search configuration published in [SR-Scientist Appendix A](https://arxiv.org/html/2510.11661v2#A1), including the operator constraints and the 100,000-evaluation limit. Seeds 42, 43, and 44 are local choices because the paper does not name its three seeds. The campaign retains the local serial float64 PySR environment and the minimum-training-loss equation selection. Each shard saves separate outputs for every seed and task. Only the official fitting split is read before fitting.

`collect_pysr_matched.py ARCHIVE` verifies all 387 task predictions after the two result trees have been collected and writes the per-seed and averaged scores, plus ID and OOD task success at the SR-Scientist tolerance rule.

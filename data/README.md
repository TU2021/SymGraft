# Data

| Directory | Coverage | Format |
| --- | --- | --- |
| `benchmarks/LSR-Synth/` | 129 tasks, four domains, fitting and ID/OOD test splits | NPZ and task JSON |
| `benchmarks/LSR-Transform/` | 111 tasks, fitting and official test split | NPZ and task JSON |
| `benchmarks/FourCase/` | Two nonlinear oscillators, E. coli growth, and stress–strain modeling | NPZ and task JSON |
| `noise/` | Three noisy fitting splits, each covering all 129 LSR-Synth tasks | NPZ and task JSON |
| `native-tasks/` | Task metadata in each baseline's native format, split by public and scoring use | JSON |
| `rl/` | 892 RL prompts, the initial candidate pools and component archives, and RL fitting and reward data | Parquet, JSON, NPZ |

The code distribution includes the LSR-Synth manifest and the three NPZ splits for `synth-0000`. The directory map above describes the layout of the full experimental data tree.

## Benchmark files

`tasks.json` maps each task ID to its observations, prompt, source dataset group, and original case identifier. In the benchmark NPZ format, `points` is an array with the observed target in column zero and the predictors in the remaining columns. Dataset paths in the manifests are relative to the repository root.

The 129-task LSR-Synth split follows the [SR-Scientist release](https://github.com/GAIR-NLP/SR-Scientist). LSR-Transform comes from [LLM-SRBench](https://github.com/deep-symbolic-mathematics/llm-srbench). The four scientific cases follow LLM-SR and have fixed ID/OOD evaluation data across seeds. Noise levels 0.001, 0.01, and 0.1 perturb the fitting targets only and reuse the clean test data.

## RL training

`rl/train892.parquet` is the training task file used by both backbones. `rl/initial-states/tasks.json` lists the archived initial states. Each task directory contains the `task`, `pool`, `bank`, and `names` fields consumed by the training tool, with the paired fitting and reward arrays.

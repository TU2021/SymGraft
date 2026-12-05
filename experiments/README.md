# Experiments

The corresponding paper settings are in [`configs/paper.json`](../configs/paper.json). Search uses up to 40 outer rounds, with a maximum of 25 LLM responses in each inner episode. At each budget point the chosen expression is selected using fitting data. Evaluation applies that expression to the held-out split.

| Experiment | Recorded driver and supporting code |
| --- | --- |
| Frozen Qwen3.5-9B | [`full-qwen/driver.py`](full-qwen/driver.py) and `module_arms.py` |
| Frozen Qwen3-Coder-30B-A3B-Instruct | [`full-coder/run_incremental.py`](full-coder/run_incremental.py) |
| Cross-round archive and conditional screening ablations | [`symgraft/run_incremental.py`](../symgraft/run_incremental.py) and [`symgraft/ablation.py`](../symgraft/ablation.py) |
| Proposal/composition and parameter adaptation ablations | [`ablation/no-reuse-no-adapt/driver.py`](ablation/no-reuse-no-adapt/driver.py) and the Qwen campaign driver |
| Independent-exploration ablation | [`ablation/no-independent-exploration/driver.py`](ablation/no-independent-exploration/driver.py) |
| Four scientific modeling cases | [`fourcase/prepare_remote.py`](fourcase/prepare_remote.py) and [`symgraft/run_llmsrbench_outer_search.py`](../symgraft/run_llmsrbench_outer_search.py) |
| Target noise | [`noise/launch_experiment.py`](noise/launch_experiment.py), with per-method dispatch under `noise/` |
| SymGraft with original BFGS | [Paper driver, runnable example and launch instructions](ablation/original-bfgs/README.md) |
| IGSR with mixed fitting | [`igsr-mixed/controller.py`](igsr-mixed/controller.py) and [IGSR adapter](../baselines/igsr/synth/igsr_mixed.py) |
| PySR and LAS-GP (Table S2) | [`table2-classic/`](table2-classic/) |

## Table IV

| Paper row | Historical arm | Intervention |
| --- | --- | --- |
| SymGraft | `FULL` / full shape | Complete pipeline |
| w/o proposal and composition | `NoReuse` | Disable component proposal and composition. Equation-level search remains active. |
| w/o cross-round archive | `H` | Use current proposals and incumbent components for composition, with no cross-round archive input. |
| w/ marginal target screening | `S` / `RandomScreen` | Rank components by marginal target correlation. The legacy name `RandomScreen` refers to a deterministic ranking. |
| w/o component adaptation | `NoAdapt` | Use inherited internal parameters during composition and coefficient fitting. |
| w/o independent exploration | `NE` | Disable the independent episode triggered by stagnation. |
| w/ original BFGS | `FULL-BFGS` | Use original BFGS in equation evaluation, composition, and final refitting. |
| IGSR + mixed fitting | `IGSR-Mixed` | Run IGSR with the mixed equation fitter used by SymGraft. |

For new runs, create a separate working directory and prepare the task manifests with [`scripts/prepare_tasks.py`](../scripts/prepare_tasks.py). The archived drivers still read their campaign-specific environment variables, including `GR_RUN`, `GR_VARIANT`, `ABLATION_ARM`, and model endpoint settings. For example, the Qwen resource driver expects `GR_EVAL_SERVED_MODEL`, `REPAIR_RESOURCE`, and `FROZEN_JULIA_ENV_FILE`. Set up those dependencies before invoking it.

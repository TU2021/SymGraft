<h1 align="center">SymGraft: Evolving LLM-Based Symbolic Regression with Adaptive Component Composition</h1>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="#paper-results">Paper results</a> ·
  <a href="training/README.md">GRPO training</a>
</p>

## Overview

A symbolic equation can fit the data poorly and still contain a useful term. **SymGraft** keeps those terms across search rounds and evaluates them in the context of the equation being built. For example, after one component captures a slow oscillation, a second component can be useful if it explains the faster oscillation left in the residual.

![SymGraft search and policy training. Archived and newly proposed components pass through shape profiling, conditional screening, composition and joint fitting. The fitted equations guide the next model episode.](figures/symgraft-method.png)

1. **Propose and retrieve.** The LLM proposes new components. The archive supplies terms extracted from earlier equations, together with their fitted internal parameters.
2. **Adapt and screen.** SymGraft tries alternative parameter values against the current residual. It selects components by the reduction in error each would add to the set already selected.
3. **Compose and refine.** Sparse sums and PySR build candidate equations. After joint fitting, the LLM uses numerical feedback to revise whole equations. Their terms become available in later rounds.

## Quickstart

To reproduce the original-BFGS ablation on the bundled LSR-Synth task, set up the search environment and model endpoint using the [single-task launch guide](experiments/ablation/original-bfgs/README.md). With Qwen3.5-9B serving on port 33601 and `MODEL` set to its local weights directory, run this command from the repository root.

```sh
python experiments/ablation/original-bfgs/run.py --task synth-0000 \
  --backbone qwen9b --model "$MODEL" --port 33601 --output runs/qwen9b-bfgs-synth-0000
```

## Experiments

The two backbones are **Qwen3-Coder-30B-A3B-Instruct** and **Qwen3.5-9B**. The search implementation lives in [symgraft/](symgraft/) and the numerical tools in [src/s1sr/](src/s1sr/). The [experiment index](experiments/README.md) maps each paper variant to its driver.

| To reproduce | Start here |
| --- | --- |
| Full SymGraft search, ablations, four scientific cases or target-noise experiments | [Experiment drivers](experiments/README.md) and [paper settings](configs/paper.json) |
| Baseline searches | [Baseline adapters and upstream implementations](baselines/README.md) |
| Fitter comparisons in Table IV | [SymGraft with original BFGS](experiments/ablation/original-bfgs/README.md) and [IGSR with mixed fitting](baselines/igsr/synth/igsr_mixed.py) |
| GRPO policy training | [Training hooks and per-backbone configurations](training/README.md) |

The code release includes the 129-task LSR-Synth manifest and the fitting, ID test and OOD test arrays for the example task. Full-suite runs require the corresponding benchmark data and model weights. The [data guide](data/README.md) gives the dataset sources, split layout and array format.

## Paper results

Each table directory contains `table.csv` for the displayed values and `task_scores.csv` for the underlying scores. The [results guide](results/README.md) describes the units and aggregation for each table.

| Table | Comparison |
| --- | --- |
| [II · LSR-Synth](<results/Table II - LSR-Synth/>) | Overall and domain-level accuracy across 129 tasks |
| [III · Four scientific modeling cases](<results/Table III - Four Scientific Modeling Cases/>) | ID and OOD accuracy across five search seeds per case |
| [IV · LSR-Synth ablation study](<results/Table IV - LSR-Synth Ablation Study/>) | Component and fitting ablations on both backbones |
| [V · Final equation alignment](<results/Table V - Final Equation Alignment/>) | Numerical agreement, term recovery and expression size on all 129 LSR-Synth tasks |
| [S2 · Non-LLM solvers](<results/Table S2 - LSR-Synth Non-LLM Solvers/>) | PySR and LAS-GP alongside both SymGraft backbones |

The [scoring code](results/score_predictions.py) computes point-wise accuracy and NMSE from predictions.

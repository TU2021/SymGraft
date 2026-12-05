# Paper results

Each folder contains the paper table (`table.csv`) and its underlying scores (`task_scores.csv`). Table percentages follow the manuscript's display precision. Per-task accuracies are fractions.

| Table | Coverage |
| --- | --- |
| [Table II - LSR-Synth](<Table II - LSR-Synth/table.csv>) | LSR-Synth, 129 tasks per method and backbone. Parentheses give the count of tasks with every point correct. |
| [Table III - Four Scientific Modeling Cases](<Table III - Four Scientific Modeling Cases/table.csv>) | Four scientific cases with Qwen3.5-9B, five seeds each. Cells give mean accuracy and sample standard deviation. |
| [Table IV - LSR-Synth Ablation Study](<Table IV - LSR-Synth Ablation Study/table.csv>) | LSR-Synth ablations and fitting controls. Columns give the two ID point accuracies and the median task NMSE. |
| [Table V - Final Equation Alignment](<Table V - Final Equation Alignment/README.md>) | Final equations from nine methods and two backbones on all 129 LSR-Synth tasks, with a standalone reproduction script. |
| [Table S2 - LSR-Synth Non-LLM Solvers](<Table S2 - LSR-Synth Non-LLM Solvers/table.csv>) | PySR, LAS-GP and the two SymGraft backbones on LSR-Synth. |

For targets with absolute magnitude at most 1e-8, a point passes when the absolute prediction error is at most 1e-9. Other points use relative error strictly below the stated threshold.

Figure data are available for the [benchmark overview](<Figure 1 - Benchmark Overview/accuracy.csv>), [LSR-Transform](<Figure 4 - LSR-Transform/accuracy.csv>) and [target noise](<Figure 6 - Target Noise/accuracy.csv>). Figure 6 reports mean ID accuracy across the same 129 tasks for SymGraft, IGSR and SR-Scientist.

Two frozen-equation replays differed from archived counts by one point. For Table IV, Coder-30B without the cross-round archive, task synth-0051, the archived strict count is 456/500. For Figure 6, Coder-30B SymGraft at 0.1% noise, task synth-0095, the archived counts are 432/500 and 323/500. Both tasks have no nonzero near-zero ID targets, so the corrected rule preserves those archived counts.

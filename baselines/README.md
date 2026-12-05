# Baselines

The subdirectories contain the adapters used for benchmark data preparation, model transport, native search, and final evaluation. `synth/`, `transform/`, and `fourcase/` identify the benchmark. The SR-Scientist frozen campaign spans LSR-Synth and LSR-Transform via its shared driver and transform queue.

| Method | Search adapter | Upstream dependency |
| --- | --- | --- |
| LaSR | `lasr/*/native_task.py` | [LibraryAugmentedSymbolicRegression.jl](https://github.com/trishullab/LibraryAugmentedSymbolicRegression.jl), `de6b22d` |
| LLM-SR | `llm-sr/*/llmsr_task.py` | [LLM-SRBench](https://github.com/deep-symbolic-mathematics/llm-srbench), `6fdbe40` |
| EvoSR-LLM | `evosr/*/evosr_task.py` | [EvoSR-LLM](https://github.com/HandingWangXDGroup/EvoSR-LLM), `0e4d95e` |
| CoEvo | `coevo/*/coevo_task.py` | Packaged paper-version compatibility source in `coevo/upstream/` |
| SR-Scientist | `sr-scientist/synth/campaign.py` | [SR-Scientist](https://github.com/GAIR-NLP/SR-Scientist) |
| RESTART | `restart/*/restart_task.py` | [RESTART](https://github.com/Liyunlun/RESTART), `c92e1c9`; E2E model weights are needed separately |
| IGSR | `igsr/*/igsr_task.py` | [IGSR](https://github.com/DrShushen/IGSR), `44af1f4` |

LaSR, CoEvo, and RESTART include the code portions of the recorded upstream checkouts with their license files. Install their language and model dependencies according to the upstream guides. For the other baselines, obtain the upstream engines from the listed repositories. Adapter scripts expect the engine at the path used by the corresponding campaign layout (for example, `repo/` or `repos/`).

Each method's public task JSON contains fitting inputs and task metadata. Keep the scoring JSON in the evaluation process. After search selects an equation on visible data, use the benchmark-specific `score_final.py` where present.

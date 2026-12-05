# Full SymGraft with original BFGS

This is the Table IV run for both frozen backbones. Equation evaluation, exported composition fitting and final refitting use the original SciPy BFGS routine with ten coefficients initialized to one and a maximum of 1,000 iterations. Proposal, the component archive, screening, sparse sums, PySR search, and native early stopping are enabled. The budget is 40 outer rounds and up to 25 model responses per round.

## Start a fresh LSR-Synth search

Use a Linux GPU host with Docker CPU/memory/PID limits, a dedicated local vLLM endpoint and the model files. The archived driver admits new tasks with at least 512 GiB free on the output filesystem. Use a new output directory for each run. The model server and the search process can use separate Python environments.

1. In a **Python 3.11 search environment**, install the repository, the model client and PySR. Prepare Julia 1.11.7 and PySR 2.6.2. Point `PYTHON_JULIAPKG_EXE` to the Julia executable, `PYTHON_JULIAPKG_PROJECT` to its writable project directory, and `JULIA_DEPOT_PATH` to its package depot. Initialize PySR once with package downloads enabled. The search driver subsequently uses that environment offline.

   ```sh
   python -m pip install -e . openai httpx transformers pysr==2.6.2
   python -c 'from pysr import PySRRegressor; import numpy as np; x=np.arange(20.).reshape(-1,1); PySRRegressor(niterations=1, parallelism="serial", binary_operators=["+", "*"], verbosity=0).fit(x, x[:,0])'
   docker build -f docker/Dockerfile -t symgraft/bfgs-tools:checked-20261203 .
   ```

2. In the **serving environment**, start vLLM on a dedicated port. Set `MODEL` to the absolute path of the chosen local model in both shells. The paper used vLLM 0.19.1. For Qwen3.5-9B:

   ```sh
   python -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name "$MODEL" \
     --host 127.0.0.1 --port 33601 --tensor-parallel-size 1 --dtype bfloat16 \
     --max-model-len 131072 --max-num-seqs 32 --max-num-batched-tokens 1024 \
     --gpu-memory-utilization .88 --enforce-eager --generation-config vllm \
     --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
   ```

   For Qwen3-Coder-30B-A3B-Instruct, use two GPUs, set tensor parallelism to 2, model length to 32768 and batched tokens to 4096, and omit the reasoning parser. Both backbones use the same 32768-token client context and 16384-token trajectory budget.

3. In the **search environment**, run a single original task against the ready server:

   ```sh
   python experiments/ablation/original-bfgs/run.py --task synth-0000 \
     --backbone qwen9b --model "$MODEL" --port 33601 --output runs/qwen9b-bfgs-synth-0000
   ```

   For Coder use `--backbone coder30b` and its model path. Omit `--task` to run all 129 tasks. Set `--concurrency` to the desired number of active tasks on the dedicated endpoint. Inspect `synth/FULL-BFGS/<task>/state.json` and the final `round-*/summary.json` under the output directory. Tool fits are recorded in round-level `fit-audit.jsonl` and model calls in `request-ledger.sqlite3`. Use the saved terminal expression and coefficients for held-out evaluation.

## Source layout

`source/` contains the archived experiment driver and its companion modules. `run.py` stages the shared [s1sr package](../../../src/s1sr/) plus the archived model-loop override in `overrides/`. `preflight.py` is the original offline driver check. [paper-source-sha256.json](paper-source-sha256.json) records the original source hashes shared by both hosts. The legacy bank helper's root path is resolved through `SYMGRAFT_RUNTIME_ROOT` in this release. The launcher targets a single existing endpoint and creates a fresh run directory.

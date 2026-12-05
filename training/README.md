# GRPO training

The [RL data](../data/README.md#rl-training) uses 892 tasks selected from the [SR-Scientist training collection](https://huggingface.co/datasets/GAIR/SR-Scientist). The two backbones share the training split and initial solver states.

- `qwen35-9b/` and `qwen3-coder-30b/` contain the scientific tool hook, training adapter, and rollout tool definitions.
- `run-overrides.json` in each backbone directory records settings extracted from the training run, with host-specific paths omitted.
- [`configs/paper.json`](../configs/paper.json) summarizes the paper's inference and Qwen training configuration. [`configs/`](configs/) also retains earlier configuration templates for reference.
- The runtime uses [SR-Scientist](https://github.com/GAIR-NLP/SR-Scientist) and its [verl](https://github.com/verl-project/verl) framework. Supply the model, the distributed launcher and its environment, and the worker-local initial-state configuration. The repository includes the training inputs and hooks. Checkpoints and worker-local campaign state remain in the training archive.

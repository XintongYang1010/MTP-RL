# MTP

Codebase for experiments around policy-aligned multi-token prediction and RL rollout acceleration.

This repository is organized as a single top-level project that vendors several upstream components together with local experiment code. Training data, checkpoints, archives, and transient outputs are intentionally excluded from version control.

## Repository Layout

- `mtp-rl/`: project-specific MTP-RL code, scripts, and integration glue
- `slime/`: RL post-training framework used for rollout and training orchestration
- `sglang/`: inference and serving stack used by rollout components
- `Megatron-LM/`: large-scale training stack
- `AutoDeco_vllm/`: vLLM-based serving/runtime code
- `CKPT/`: local checkpoints, ignored by git
- `DATA/`: local datasets, ignored by git

## Quick Start

For the project-specific workflow, start with:

```bash
cd mtp-rl
sed -n '1,120p' README.md
```

The `mtp-rl/README.md` file contains the shortest path for:

- environment setup
- MTP-related model code placement
- RL training launch

## Notes

- This repository contains local copies of large upstream projects. Treat them as source snapshots integrated for experiments.
- Large artifacts such as checkpoints, dataset directories, archives, compiled binaries, logs, and temporary outputs should stay out of git.
- If you add new training or evaluation outputs, keep them under ignored directories such as `logs/`, `outputs/`, `checkpoints/`, or `CKPT/`.

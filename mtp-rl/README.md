# MTP-RL: Acceleration of Reinforcement Learning Rollouts with Policy-Aligned Multi-Token Prediction

---
## Pull and Start Docker Container
Docker of Slime+SGlang: docker pull rlsys/slime:latest

## MTP-Equipped stage
The environment of ms-swift is followed by [ms-swift repository](https://github.com/modelscope/ms-swift).
```code
cd ms-swift
pip install -e .
pip install transformers==4.54.0
cd ../scripts
sh sft.sh
```

## Advtange-aware MTP optimization stage
The environment of slime is followed by [slime repository](https://github.com/THUDM/slime/blob/main/docs/en/get_started/quick_start.md).
1. Create a new MTP architecture for qwen2.5 in sglang, where "***" represent the path of your sglang directory.
```code
cp utils/qwen2.5-nextn.py ***/sglang/python/sglang/srt/models
```

1. Create MTP-RL for RL training in megatron, where "***" represent the path of your megatron directory
```code
cp utils/gpt_model.py ***/megatron/core/models/gpt/gpt_model.py
```

2. Running reinforcement learning
```code
cd slime
bash scripts/run-qwen2.5-7b-nextn-rl-eagle.sh
```
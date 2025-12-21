# Dreamer Reimplementation

A minimal reimplementation of Dreamer V1 (Hafner et al. 2020) for educational purposes.

AI assistance used for understanding the paper, searching for implementation details, high-level planning, bug fixes, and some docstrings/documentation. Otherwise, no AI coding assistance, no agent-mode, no referencing the official code repositories.

## Overview

This repository implements the core components of world model-based reinforcement learning:

- **World Model**: RSSM (Recurrent State-Space Model) with encoder/decoder for learning environment dynamics
- **Actor-Critic Agent**: Learns behaviors from imagined trajectories in the latent world model
- **Replay Buffer**: Stores and samples experience sequences for training

## Usage

Install dependencies:
```bash
pip install -r requirements.txt
```

Run training:
```bash
python main.py --epochs 100 --verbose
```

Tested on single NVIDIA H200 GPU using the `Hopper` gymnasium environment.

## Progress

- [x] Replay buffer with sequence sampling
- [x] Gym wrapper
- [x] World model
- [x] Actor-Critic agent with latent imagination
- [x] Incorporate discount model
- [x] Training loop
- [x] Tests for buffer
- [x] Tests for world model
- [ ] Tests for agent
- [ ] Weights & biases integration
- [ ] Replicate all experiments from the paper
- [ ] Multi-GPU training
- [ ] Additional Gymnasium environments (Walker, Cheetah, etc.)
- [ ] Evaluation benchmarks and episode return tracking
- [ ] Resume training from checkpoints
- [ ] Additional cleanup and reorganization for clarity

## Comparison to Other Implementations

Other public implementations of Dreamer exist. I did not reference the code of any of the implementations during development.

| | This repo | [Official TF1](https://github.com/google-research/dreamer) | [Official TF2](https://github.com/danijar/dreamer) | [dreamer-pytorch](https://github.com/juliusfrost/dreamer-pytorch) |
|---|---|---|---|---|
| Framework | PyTorch | TensorFlow 1 | TensorFlow 2 | PyTorch |
| Environments | Gymnasium + MuJoCo | dm_control, Atari, DMLab | dm_control | dm_control |

**Differences from Official TF2:**
After finishing, here are differences I've found from the official implementation:
- **Value/Reward models**: The official code outputs `tfp.distributions.Independent(tfp.distributions.Normal(...))` and calls `.mode()` to get predictions. This repo directly outputs the mean. Note that the mode of a Gaussian equals its mean, so the implementations should be equivalent
- **Horizon boundary**: The official implementation imagines for `H` steps but slices `[:-1]` for the actor/critic loss (training on `H-1` steps) and uses the final step only for bootstrapping. This repo trains on all `H` steps (using `H+1`th value for bootstrapping, which is available since `imagine` returns the full trajectory).

## References

- **Dreamer**: Hafner et al., *Dream to Control: Learning Behaviors by Latent Imagination*, ICLR 2020  
  [https://arxiv.org/abs/1912.01603](https://arxiv.org/abs/1912.01603)

- **PlaNet**: Hafner et al., *Learning Latent Dynamics for Planning from Pixels*, ICML 2019  
  [https://arxiv.org/abs/1811.04551](https://arxiv.org/abs/1811.04551)


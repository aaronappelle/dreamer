# Dreamer Implementation Plan

Based on the [Dreamer paper](paper/dreamer.pdf) and `main.py` structure.

## Phase 1: Infrastructure & Data Management
**Goal:** Enable interaction with the environment and storage of experience sequences.

- [ ] **Dependencies**: Update `requirements.txt` with deep learning framework (PyTorch recommended) and utilities.
- [ ] **Replay Buffer (`buffer.py`)**:
    - [ ] Implement storage for episodes (observations, actions, rewards, terminals).
    - [ ] Implement sequence sampling: retrieve batches of trajectory chunks (e.g., length $L=50$).
    - [ ] Ensure efficient memory usage (e.g., store images as `uint8`, cast to float on sampling).
- [ ] **Environment Wrapper**:
    - [ ] Wrappers for resizing/preprocessing observations (64x64 RGB).
    - [ ] Action repeat (if necessary for the specific environment).

## Phase 2: World Model (Dynamics Learning)
**Goal:** Learn to predict future states and observations from past experience.
*Reference: `main.py` lines 9-15*

- [ ] **Architecture (`models.py`)**:
    - [ ] **Encoder**: CNN to compress 64x64 image observations into embeddings.
    - [ ] **Recurrent State Space Model (RSSM)**:
        - [ ] **Deterministic Path**: GRU/RNN cell to propagate state $h_t$.
        - [ ] **Stochastic Path**: VAE components (Prior $p(z_t | h_t)$ and Posterior $q(z_t | h_t, o_t)$).
    - [ ] **Observation Decoder**: Transposed CNN to reconstruct image from state ($h_t, z_t$).
    - [ ] **Reward Predictor**: Dense network to estimate reward $r_t$ from state.
- [ ] **Loss Functions**:
    - [ ] Reconstruction loss (Log-likelihood of image).
    - [ ] KL Divergence loss (between Posterior and Prior).
    - [ ] Reward prediction error.

## Phase 3: Behavior Learning (Actor-Critic)
**Goal:** Learn a policy entirely within the latent imagination of the World Model.
*Reference: `main.py` lines 17-27*

- [ ] **Imagination Engine**:
    - [ ] Function to rollout trajectories using *only* the World Model (start from real buffer states, predict forward).
- [ ] **Value Model (Critic)**:
    - [ ] Network to estimate value $V(s)$ of a latent state.
    - [ ] Implementation of $\lambda$-return (generalized advantage estimation) for value targets.
- [ ] **Action Model (Actor)**:
    - [ ] Network to output action distribution given latent state.
    - [ ] Loss function: Maximize estimated value gradients (backprop through the dynamics model).

## Phase 4: Integration & Main Loop
**Goal:** Combine all components into the training loop.
*Reference: `main.py`*

- [ ] **Initialization**:
    - [ ] Collect seed episodes with random actions.
- [ ] **Training Loop**:
    - [ ] **Dynamics Step**: Sample real data -> Train World Model.
    - [ ] **Behavior Step**: Imagine trajectories -> Train Actor/Critic.
    - [ ] **Interaction Step**: Execute policy in environment -> Store new episode.
- [ ] **Logging & Evaluation**:
    - [ ] Log reconstruction images (to verify model learns).
    - [ ] Log episode rewards.
    - [ ] Save model checkpoints.

## Phase 5: Refinement
- [ ] Hyperparameter tuning (sequence length, batch size, learning rates).
- [ ] Support for multiple environments (DM Control vs Gym).

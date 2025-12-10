## Phase 1: The Foundation (Data & Buffer)
**Goal:** Build the "Memory" of the agent. Without this, the agent has no data to learn from.
*Reference: `main.py` line 1 ("Initialize dataset") and `paper/sections/experiments.tex` ("Agent observations are images of shape 64x64x3")*

- [ ] **Dependencies**: Update `requirements.txt` with `torch`, `torchvision`, `numpy`, `matplotlib`, `imageio` (for GIFs).
- [ ] **Replay Buffer (`buffer.py`)**:
    - [ ] **Concept**: A database `D` storing past episodes.
    - [ ] **Storage**: Store episodes as lists of arrays. Efficiently store images as `uint8` (0-255).
    - [ ] **Sampling**: Implement `sample(batch_size, chunk_length)` to return sequences of length $L$ (e.g., $L=50$).
        - *Why sequences?* Dreamer needs context ($o_{<t}, a_{<t}$) to predict the future.
- [ ] **Gym Wrapper (`env.py`)**:
    - [ ] Resize observations to 64x64 RGB.
    - [ ] Normalize actions to range [-1, 1].
    - [ ] Implement `ActionRepeat` (default $R=2$) to speed up training.
- [ ] **Verification**:
    - [ ] Script to collect 1 random episode, save to buffer, sample a batch, and save it as a GIF to verify data integrity.

## Phase 2: The World Model (The "Brain")
**Goal:** Learn to predict the future.
*Reference: `paper/sections/dynamics.tex` (Eq 1: "Representation model", "Transition model", "Observation model")*

- [ ] **Architecture (`models.py`)**:
    - [ ] **Encoder**: 4-layer CNN to compress 64x64 image $\rightarrow$ feature vector.
    - [ ] **RSSM (Recurrent State Space Model)**:
        - [ ] **Deterministic**: GRU Cell (Memory of the past).
        - [ ] **Stochastic**: VAE (Handles uncertainty/multiple futures).
    - [ ] **Decoder**: Transposed CNN to reconstruct image from latent state.
- [ ] **Visual Verification**:
    - [ ] Train on buffer data.
    - [ ] **Crucial Test**: Feed 50 steps, predict steps 51-60 open-loop. Generate a side-by-side GIF (Real vs. Dream).
    - [ ] *If the dream looks like static, stop and debug. Do not proceed to Phase 3.*

## Phase 3: The Agent (The "Player")
**Goal:** Learn to play inside the dream.
*Reference: `paper/sections/behavior.tex` ("Learning action and value models from predicted latent trajectories")*

- [ ] **Components**:
    - [ ] **Actor**: Policy network $q(a_t|s_t)$.
    - [ ] **Critic**: Value network $v(s_t)$.
- [ ] **Dream Training**:
    - [ ] Rollout trajectories in latent space (using RSSM).
    - [ ] Calculate Value targets ($\lambda$-return).
    - [ ] Update Actor to maximize Value.

## Phase 4: Integration
**Goal:** Close the loop.
*Reference: `main.py`*

- [ ] **Training Loop**:
    - [ ] Collect Data $\rightarrow$ Train World Model $\rightarrow$ Train Behavior $\rightarrow$ Repeat.

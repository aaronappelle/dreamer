import os
from dataclasses import dataclass

import cv2
import gymnasium as gym
import numpy as np
import torch
from tqdm import tqdm

from agent import DreamerAgent
from world_model import WorldModel

os.environ["MUJOCO_GL"] = "egl"


class Episode:
    """
    Stores data for a single episode.

    Attributes:
        observation (np.ndarray): Shape (T, H, W, 3). Visual observations (uint8).
        action (np.ndarray): Shape (T, D). Actions taken (float32).
        reward (np.ndarray): Shape (T,). Rewards received (float32).
        discount (np.ndarray): Shape (T,). Discount factors (float32).
                               Usually 1.0, and 0.0 for terminal steps.
        terminated (bool): Whether the episode ended due to terminal state.
        truncated (bool): Whether the episode ended due to time limit.
        length (int): The episode length, i.e., number of steps.
    """

    def __init__(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        discount: np.ndarray,
        terminated: bool,
        truncated: bool,
    ):

        self.observation = observation
        self.action = action
        self.reward = reward
        self.discount = discount
        self.terminated = terminated
        self.truncated = truncated

        # computed properties
        self.T = self.action.shape[0]
        if len(observation) != self.T or len(reward) != self.T:
            raise ValueError("Inconsistent dimensions.")

        self.H = self.observation.shape[1]
        self.W = self.observation.shape[2]
        self.action_dim = self.action.shape[1]

    def to_video(self, path: str, fps: int = 30) -> None:
        """
        Creates a video from the episode observations.

        Args:
            path: Output path for the video file (e.g., 'episode.mp4').
            fps: Frames per second for the video.
        """
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(path, fourcc, fps, (self.W, self.H))

        for frame in self.observation:
            # Convert RGB to BGR for OpenCV
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(bgr_frame)

        writer.release()

    def to_gif(self, path: str, fps: int = 15) -> None:
        """
        Creates a GIF from the episode observations.

        Args:
            path: Output path for the GIF file (e.g., 'episode.gif').
            fps: Frames per second for the GIF.
        """
        import imageio

        imageio.mimsave(path, self.observation, fps=fps)


class GymWrapper(gym.Wrapper):
    def __init__(self, env, resolution: tuple[int, int] = (64, 64)):
        if env.render_mode != "rgb_array":
            raise ValueError("Environment must be able to render images")

        super().__init__(env)
        self.resolution = resolution
        self.H, self.W = resolution
        self.obs_space = gym.spaces.Box(
            low=0, high=255, shape=(self.H, self.W, 3), dtype=np.uint8
        )

    def _render(self) -> np.ndarray:
        """Renders the current environment as an image and returns the resized observation"""
        image = self.env.render()
        # Not necessary: just pass resolution into _create_env
        # obs = cv2.resize(image, self.resolution, interpolation=cv2.INTER_AREA)
        # Note: using .copy() to avoid error: "At least one stride in the given
        # numpy array is negative, and tensors with negative strides are not currently supported."
        # Seems to be caused by gym rendering a downsampled resolution 64x64 instead of original
        # resolution and then manually downsampling with opencv
        return image.copy()

    def step(self, action):
        """Takes an action in the environment

        Returns:
            obs: (H, W, ActDim) image rendered using GymWrapper
            reward: (1,)
            terminated: bool
            truncated: bool
            info: dict
        """
        state, reward, terminated, truncated, info = self.env.step(action)
        obs = self._render()
        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        """Resets the environment and returns the new observation image"""
        state, info = self.env.reset(**kwargs)
        obs = self._render()
        return obs, info


class ActionRepeat(gym.Wrapper):
    def __init__(self, env, repeat: int = 2):
        super().__init__(env)
        self.repeat = repeat

    def step(self, action):
        total_reward = 0.0
        for _ in range(self.repeat):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info


class Buffer:
    """Replay Buffer: database that stores the history of what the agent has seen and done"""

    def __init__(
        self,
        seed: int = 42,
        n_frames: int = 1000,
        env_name: str = "Hopper-v5",
        terminate_when_unhealthy: bool = False,
        discount: float = 0.99,
    ):

        self.env_name = env_name
        self.n_frames = n_frames
        self.default_discount = discount

        # NOTE: Original code uses DMC, not Gymnasium!
        # "We pair Dreamer with existing representation learning methods and evaluate it
        # on the DeepMind Control Suite (DMC)."
        # DMC normally does NOT terminate when unhealthy, so we set false here.
        # Enabling this can cause very short rollouts with random actions.
        # When terminate_when_unhealthy is False, the episode will continue even if the
        # agent is unhealthy up to the max episode steps, i.e. always 1000.
        self.terminate_when_unhealthy = terminate_when_unhealthy

        self.env = self._create_env("rgb_array")
        self.action_dim = self.env.action_space.shape[0]  # 3 for Hopper
        self.seed = seed
        self.env.action_space.seed(self.seed)
        self.ep_count = 0  # track num episodes created

    def _create_env(self, render_mode, repeat: int = 2) -> gym.Env:
        """
        See Sec. 6 'Control Tasks'
        Creates environment with 1000 steps by default and action repeat of 2x
        """
        try:
            gym_env = gym.make(
                self.env_name,
                max_episode_steps=self.n_frames,
                render_mode=render_mode,
                terminate_when_unhealthy=self.terminate_when_unhealthy,
                width=64,
                height=64,
            )
        except:
            print("Warning: environment doesn't support terminate_when_unhealthy")
            gym_env = gym.make(
                self.env_name,
                max_episode_steps=self.n_frames,
                render_mode=render_mode,
                width=64,
                height=64,
            )

        env = gym_env
        if repeat > 1:
            env = ActionRepeat(env, repeat=repeat)

        env = GymWrapper(env)
        return env

    def create_episode(self, seed: int = None, verbose: bool = False):
        """
        Runs a full episode and stores it.

        Sec. 3 Learning objective
        'In tasks with early termination, the world model also predicts the discount factor
        from each latent state to weigh the time steps in Equations 7 and 8 by the
        cumulative product of the predicted discount factors, so terms are weighted down
        based on how likely the imagined trajectory would have ended.'

        Appendix A. Discrete control
        'We predict the discount factor from the latent state with a binary classifier that
        is trained towards the soft labels of 0 and gamma'
        """
        if seed is None:
            seed = self.seed + self.ep_count

        observations, actions, rewards, discounts = [], [], [], []

        obs, info = self.env.reset(seed=seed)
        done = False

        # Max steps is 500 (1000 env steps / 2 action repeat)
        pbar = tqdm(total=self.n_frames // 2, desc="Episode steps", disable=not verbose)
        while not done:
            action = self.env.action_space.sample()
            next_obs, reward, terminated, truncated, info = self.env.step(action)

            observations.append(obs)
            actions.append(action)
            rewards.append(reward)

            # Discount is 0.0 if terminated, default gamma otherwise (even if truncated)
            discount = 0.0 if terminated else self.default_discount
            discounts.append(discount)

            done = terminated or truncated  # truncated is True if longer than n_frames
            obs = next_obs
            pbar.update(1)
        pbar.close()

        self.ep_count += 1

        ep = Episode(
            observation=np.array(observations),
            action=np.array(actions),
            reward=np.array(rewards),
            discount=np.array(discounts),
            terminated=terminated,
            truncated=truncated,
        )
        return ep

    def create_dataset(self, n_episodes: int = 5, verbose: bool = False):

        self.episodes = []

        for i in range(n_episodes):
            if verbose:
                print(f"Creating episode {i}")
            current_seed = self.seed + self.ep_count
            self.episodes.append(self.create_episode(current_seed, verbose=verbose))

    def sample(self, batch_size: int = 50, seq_length: int = 50):
        """
        Appendix A: Hyper Parameters - Learning Updates
            "We draw batches of 50 sequences of length 50"
        """
        # Filter to episodes long enough for the sequence
        valid_episodes = [ep for ep in self.episodes if ep.T >= seq_length]
        if len(valid_episodes) == 0:
            raise ValueError(
                f"No episodes with length >= {seq_length}. "
                f"Episode lengths: {[ep.T for ep in self.episodes]}"
            )

        batch_episodes = np.random.choice(valid_episodes, size=batch_size, replace=True)

        # Extract of episode lengths
        ep_lengths = np.array([ep.T for ep in batch_episodes])

        # Compute max possible start index for each episode (shape: [batch_size])
        valid_starts = ep_lengths - seq_length

        # Sample a random start index for each episode using vectorized random integers
        # +1 because randint is exclusive on upper bound, and we need to handle max_start=0 case
        starts = np.array(
            [np.random.randint(max_start + 1) for max_start in valid_starts]
        )
        ends = starts + seq_length

        batch_obs, batch_act, batch_reward, batch_discount = [], [], [], []

        for ep, start, end in zip(batch_episodes, starts, ends):
            batch_obs.append(ep.observation[start:end])
            batch_act.append(ep.action[start:end])
            batch_reward.append(ep.reward[start:end])
            batch_discount.append(ep.discount[start:end])

        return (
            np.array(batch_obs),
            np.array(batch_act),
            np.array(batch_reward),
            np.array(batch_discount),
        )

    def create_exploration(
        self,
        agent: DreamerAgent,
        world_model: WorldModel,
        device: str = "cuda",
        seed: int = None,
        verbose: bool = False,
    ):
        if seed is None:
            seed = self.seed + self.ep_count
        """
        Allows the agent to explore in the real environment using its learned
        policy. 

        Appendix A, Environment Interaction: 
        "We iterate between 100 training steps and collecting 1 episode by executing
        the predicted mode action with Normal(0,0.3) exploration noise"
        """
        observations, actions, rewards, discounts = [], [], [], []

        ## Reset environment
        obs, info = self.env.reset(seed=seed)
        done = False

        h_start = torch.zeros(1, world_model.rssm.hidden_size).to(device)
        s_start = torch.zeros(1, world_model.rssm.latent_dim).to(device)
        a_start = torch.zeros(1, agent.actor.action_dim).to(device)

        h_t, s_t, a_t = h_start, s_start, a_start

        ##### Loop time steps T=1..T #####
        pbar = tqdm(total=self.n_frames // 2, desc="Episode steps", disable=not verbose)
        while not done:
            o_t = torch.tensor(obs, dtype=torch.float32)
            o_t = o_t.permute(2, 0, 1)  # (H, W, C) -> (C, H, W)
            o_t = o_t.unsqueeze(0)  # (C, H, W) -> (1, C, H, W)
            o_t = o_t.to(device) / 255.0
            with torch.no_grad():
                emb = world_model.encoder(o_t)  # (T, 1024)

                ## Compute model states s_t ~ p_theta(s_t | s_{t-1}, a_{t-1}, o_t)
                s_next, h_next, _, _, _, _ = world_model.rssm.step(
                    s_t, h_t, a_t, embed=emb
                )

                ## Compute action a_t ~ q_phi(a_t | s_t)
                act = agent.actor(h_next, s_next)
                ## Add exploration noise to action
                # Dreamer, Appendix A
                # "We iterate between 100 training steps and collecting 1 episode by executing the predicted mode action with Normal(0,0.3) exploration noise"
                a_next = act + torch.randn_like(act) * 0.3

                # OPTIONAL: does the gym env automatically do this?
                # act is guaranteed to be [-1,1] because of tanh, but we are adding noise,
                # so it's possible to go outside
                # a_t = torch.clamp(a_t, -1.0, 1.0)

            act_next = a_next.cpu().numpy().flatten()
            ## Execute action and observe reward r_t and next observation o_{t+1}
            obs_next, reward, terminated, truncated, info = self.env.step(act_next)

            observations.append(obs)
            actions.append(act_next)
            rewards.append(reward)

            # Discount is 0.0 if terminated, default gamma otherwise (even if truncated)
            discount = 0.0 if terminated else self.default_discount
            discounts.append(discount)

            done = terminated or truncated  # truncated is True if longer than n_frames

            s_t = s_next
            h_t = h_next
            a_t = a_next
            obs = obs_next

            pbar.update(1)
        pbar.close()

        self.ep_count += 1

        ep = Episode(
            observation=np.array(observations),
            action=np.array(actions),
            reward=np.array(rewards),
            discount=np.array(discounts),
            terminated=terminated,
            truncated=truncated,
        )
        return ep

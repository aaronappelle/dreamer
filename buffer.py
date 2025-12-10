import gymnasium as gym
import numpy as np
import cv2
from dataclasses import dataclass
import os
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
    def __init__(self, observation: np.ndarray, action:np.ndarray, reward:np.ndarray,
                discount: np.ndarray, terminated: bool, truncated: bool):
    
        self.observation = observation
        self.action = action
        self.reward = reward
        self.discount = discount
        self.terminated = terminated
        self.truncated = truncated
        
        # computed properties
        self.T = self.action.shape[0]
        if len(observation) != self.T or len(reward) != self.T:
            raise ValueError('Inconsistent dimensions.')

        self.H = self.observation.shape[1]
        self.W = self.observation.shape[1]
        self.action_dim = self.action.shape[1]


class GymWrapper(gym.Wrapper):
    def __init__(self, env, resolution: tuple[int, int] = (64, 64)):
        if env.render_mode != 'rgb_array':
            raise ValueError('Environment must be able to render images')

        super().__init__(env)
        self.resolution = resolution
        self.H, self.W = resolution
        self.obs_space = gym.spaces.Box(
            low=0, high=255, shape=(64,64,3), dtype=np.uint8
            )

    def _render(self) -> np.ndarray:
        """Renders the current environment as an image and returns the resized observation"""
        image = self.env.render()
        obs = cv2.resize(image, self.resolution, interpolation=cv2.INTER_AREA)
        return obs
    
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
    def __init__(self, env, repeat: int=2):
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
    def __init__(self, seed: int=42, n_frames: int=1000, env_name: str='Hopper-v5'):
        self.env_name = env_name
        self.env = self._create_env('rgb_array')
        self.seed = seed
        self.ep_count = 0 # track num episodes created
        
    def _create_env(self, render_mode, repeat: int=2) -> gym.Env:
        """
        See Sec. 6 'Control Tasks'
        Creates environment with 1000 steps by default and action repeat of 2x
        '"""
        gym_env = gym.make(self.env_name,
            max_episode_steps=1000,
            render_mode=render_mode)
        
        # Action repeat
        if repeat > 1:
            env = ActionRepeat(gym_env, repeat=2)
        
        env = GymWrapper(gym_env)
        return env

    def create_episode(self):
        """
        Runs a full episode and stores it.

        Sec. 3 Learning objective 
        'In tasks with early termination, the world model also predicts the discount factor from each latent
        state to weigh the time steps in Equations 7 and 8 by the cumulative product of the predicted discount
        factors, so terms are weighted down based on how likely the imagined trajectory would have ended.'

        Appendix A. Discrete control
        'We predict the discount factor from the latent state with a binary classifier that is trained towards the soft labels of 0 and gamma'
        """
        observations, actions, rewards, discounts = [], [], [], []

        obs, info = self.env.reset()
        done = False
        while not done:
            action = self.env.action_space.sample()
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            
            observations.append(obs)
            actions.append(action)
            rewards.append(reward)

            # Discount is 0.0 if terminated, 1.0 otherwise (even if truncated)
            discount = 0.0 if terminated else 1.0
            discounts.append(discount)
            
            done = terminated or truncated  # truncated is True if longer than n_frames
            obs = next_obs

        self.ep_count += 1

        ep = Episode(
            observation=np.array(observations),
            action=np.array(actions),
            reward=np.array(rewards),
            discount=np.array(discounts),
            terminated=terminated,
            truncated=truncated
        )
        return ep

    def create_dataset(self, n_episodes: int = 5):

        self.episodes = []

        for _ in range(n_episodes):
            current_seed = self.seed + self.ep_count
            obs, info = self.env.reset(seed=current_seed)
            self.episodes.append(self.create_episode())

    def sample(self, batch_size: int=50, seq_length: int=50):
        """
        Appendix A: Hyper Parameters - Learning Updates
            "We draw batches of 50 sequences of length 50"
        """

        batch_episodes = np.random.choice(self.episodes, size=batch_size)
        
        # Extract of episode lengths
        ep_lengths = np.array([ep.T for ep in batch_episodes])

        # Compute max possible start index for each episode (shape: [batch_size])
        valid_starts = ep_lengths - seq_length

        # Sample a random start index for each episode using vectorized random integers
        starts = np.array([np.random.randint(max_start) for max_start in valid_starts])
        ends = starts + seq_length

        batch_obs, batch_act, batch_reward, batch_discount = [],[],[],[]

        for ep, start, end in zip(batch_episodes, starts, ends):
            batch_obs.append(ep.observation[start:end])
            batch_act.append(ep.action[start:end])
            batch_reward.append(ep.reward[start:end])
            batch_discount.append(ep.discount[start:end])

        return np.array(batch_obs), np.array(batch_act), np.array(batch_reward), np.array(batch_discount)
import pytest
import gymnasium as gym
from buffer import Buffer, GymWrapper, Episode, ActionRepeat
import numpy as np


@pytest.fixture
def env():
    return gym.make('Hopper-v5', max_episode_steps=1000, render_mode='rgb_array')

@pytest.fixture
def seed():
    return 42

def test_wrapper(env):
    env = GymWrapper(env)
    obs, info = env.reset()
    action = env.action_space.sample()
    o, r, term, trunc, info = env.step(action)
    print(o, r, term, trunc, info)

    assert o.shape == (64, 64, 3)
    assert type(r) == np.float64
    assert 'reward_ctrl' in info
    assert 'reward_forward' in info
    assert 'reward_survive' in info

def test_repeat(seed):
    env = gym.make('Hopper-v5', max_episode_steps=1000, render_mode='rgb_array')
    env_temp = gym.make('Hopper-v5', max_episode_steps=1000, render_mode='rgb_array')
    env_repeat = ActionRepeat(env_temp, repeat=2)

    env.reset(seed=seed)
    env_repeat.reset(seed=seed)

    action = env.action_space.sample()

    # Take 2x action in the original env
    _, r1, _, _, _ = env.step(action)
    _, r2, _, _, _ = env.step(action)

    # Take action once in the repeat env
    _, r_rep, _, _, _ = env_repeat.step(action)

    # Verify they are the same
    assert (r1+r2) == r_rep
    # assert np.isclose(r1+r2, r_rep)
    
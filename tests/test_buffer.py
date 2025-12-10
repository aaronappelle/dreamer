import pytest
import gymnasium as gym
from buffer import Buffer, GymWrapper, Episode
import numpy as np


@pytest.fixture
def env():
    return gym.make('Hopper-v5', max_episode_steps=1000, render_mode='rgb_array')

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
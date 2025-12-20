import os

import gymnasium as gym
import numpy as np
import pytest

from buffer import ActionRepeat, Buffer, Episode, GymWrapper

np.random.seed(42)


@pytest.fixture
def env():
    return gym.make("Hopper-v5", max_episode_steps=1000, render_mode="rgb_array")


@pytest.fixture
def seed():
    return 42


@pytest.fixture
def episode():
    return Episode(
        observation=np.random.randint(0, 256, size=(1000, 64, 64, 3)),
        action=np.random.rand(1000, 3),
        reward=np.random.rand(1000) - 1,
        discount=np.random.randint(0, 2, size=(1000,)),
        terminated=False,
        truncated=False,
    )


@pytest.fixture
def buffer(seed):
    return Buffer(seed=seed, terminate_when_unhealthy=True)


@pytest.fixture
def buffer_fast(seed):
    return Buffer(seed=seed, n_frames=200)


def test_wrapper(env, seed):
    env = GymWrapper(env)
    obs, info = env.reset(seed=seed)
    action = env.action_space.sample()
    o, r, term, trunc, info = env.step(action)
    print(o, r, term, trunc, info)

    assert o.shape == (64, 64, 3)
    assert type(r) == np.float64
    assert "reward_ctrl" in info
    assert "reward_forward" in info
    assert "reward_survive" in info


def test_repeat(seed):
    env = gym.make("Hopper-v5", max_episode_steps=1000, render_mode="rgb_array")
    env_temp = gym.make("Hopper-v5", max_episode_steps=1000, render_mode="rgb_array")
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
    assert (r1 + r2) == r_rep
    # assert np.isclose(r1+r2, r_rep)


def test_episode(episode):
    # print(episode.observation.shape, episode.action.shape, episode.reward.shape)
    assert episode.T == 1000
    assert episode.H == episode.W == 64
    assert episode.action_dim == 3


def test_env(buffer):
    assert buffer.env.spec.id == "Hopper-v5"
    assert buffer.env.spec.max_episode_steps == 1000


def test_episode(buffer, buffer_fast, seed):
    ep = buffer.create_episode(seed, verbose=True)
    # Check that seeding works and we always return the same sample
    assert ep.T == 29
    if ep.terminated:
        assert ep.discount[-1] == 0.0
    else:
        assert ep.discount[-1] == 1.0
    ep.to_video("tests/test_video.mp4")

    # Check that the video file exists and is not empty (>0 bytes)
    assert os.path.isfile("tests/test_video.mp4")
    assert os.path.getsize("tests/test_video.mp4") > 0

    ep2 = buffer_fast.create_episode(seed, verbose=True)
    ep2.to_video("tests/test_video_long.mp4")


def test_dataset(buffer, seed):
    buffer.create_dataset(n_episodes=2)
    assert hasattr(buffer, "episodes")
    assert buffer.episodes[0].T > 0


def test_sample(buffer_fast):
    batch_size = 2
    seq_length = 50
    # Need enough episodes to have some >= seq_length (random actions cause early termination)
    buffer_fast.create_dataset(n_episodes=1, verbose=True)
    obs, act, rew, disc = buffer_fast.sample(
        batch_size=batch_size, seq_length=seq_length
    )

    assert obs.shape[0] == act.shape[0] == rew.shape[0] == disc.shape[0] == batch_size
    assert obs.shape[1] == act.shape[1] == rew.shape[1] == disc.shape[1] == seq_length

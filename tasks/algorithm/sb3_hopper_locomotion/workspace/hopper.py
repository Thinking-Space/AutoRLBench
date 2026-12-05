"""Bridge the native dynamics to the four-tuple Gym collector API."""
import gym
import gymnasium
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


class Hopper(gym.Env):
    def __init__(self):
        self.sim = gymnasium.make("Hopper-v5").unwrapped
        self.pending_seed = None
        self.observation_space = self.box(self.sim.observation_space)
        self.action_space = self.box(self.sim.action_space)

    @staticmethod
    def box(space):
        return gym.spaces.Box(low=space.low, high=space.high, dtype=space.dtype)

    def seed(self, seed=None):
        self.pending_seed = seed
        return [seed]

    def reset(self):
        obs, _ = self.sim.reset(seed=self.pending_seed)
        self.pending_seed = None
        return obs

    def step(self, action):
        obs, reward, terminated, truncated, info = self.sim.step(action)
        assert not truncated, "unwrapped dynamics unexpectedly imposed a collection limit"
        return obs, reward, terminated, info

    def close(self):
        self.sim.close()


def training_env():
    return gym.wrappers.TimeLimit(Hopper(), max_episode_steps=32)


def make_model(seed, env=None):
    if env is None:
        env = DummyVecEnv([training_env] * 8)
    return PPO("MlpPolicy", env, seed=seed, device="cpu", learning_rate=3e-4,
               n_steps=128, batch_size=64, n_epochs=4, gamma=.99, gae_lambda=.95,
               clip_range=.2, verbose=1)


def evaluate(model):
    envs = [Hopper() for _ in range(32)]
    for i, env in enumerate(envs):
        env.seed(72000 + i)
    obs = np.stack([env.reset() for env in envs])
    returns = np.zeros(32)
    discounted = np.zeros(32)
    length = np.zeros(32, dtype=int)
    active = np.ones(32, dtype=bool)
    for t in range(1000):
        actions, _ = model.predict(obs, deterministic=True)
        for i in np.flatnonzero(active):
            obs[i], reward, ended, _ = envs[i].step(actions[i])
            discounted[i] += .99**t * reward
            returns[i] += reward
            length[i] += 1
            active[i] = not ended
        if not active.any():
            break
    for env in envs:
        env.close()
    return {"eval_mean_discounted_return": float(discounted.mean()),
            "eval_mean_return": float(returns.mean()), "mean_length": float(length.mean()),
            "episodes": [{"seed": 72000+i, "length": int(length[i]), "return": returns[i],
                          "discounted": discounted[i]} for i in range(32)]}

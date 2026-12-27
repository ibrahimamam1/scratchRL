import copy, random
from collections import deque
import numpy as np
import torch
from torch import nn
import gymnasium as gym

class DQN:
    def __init__(self, env, buffer_size=10_000, epsilon=1.0, minibatch=32,
                 target_update_steps=500, gamma=0.99, lr=1e-3):
        self.env, self.epsilon, self.gamma = env, epsilon, gamma
        self.step = 0
        self.minibatch, self.C = minibatch, target_update_steps
        self.buffer = deque(maxlen=buffer_size)
        assert (
            isinstance(env.observation_space, gym.spaces.Box)
            and len(env.observation_space.shape) == 1
        ), (
            "DQN expects a flat 1D Box observation space. "
            "Wrap your environment with gymnasium.wrappers.FlattenObservation(env)."
        )
        obs_dim = env.observation_space.shape[0]
        self.q = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, env.action_space.n),
        )
        self.q_target = copy.deepcopy(self.q)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)

    def _tensor(self, obs):
        return torch.as_tensor(np.asarray(obs), dtype=torch.float32)

    def act(self, obs):
        if random.random() < self.epsilon:
            return self.env.action_space.sample()
        with torch.no_grad():
            return self.q(self._tensor(obs).unsqueeze(0)).argmax(1).item()

    def learn(self):
        batch = random.sample(self.buffer, self.minibatch)
        s, a, r, s2, term = map(np.array, zip(*batch))
        q = self.q(self._tensor(s)).gather(1, torch.as_tensor(a)[:, None]).squeeze(1)
        with torch.no_grad():
            next_q = self.q_target(self._tensor(s2)).max(1).values
            not_term = 1 - torch.as_tensor(term, dtype=torch.float32)
            y = torch.as_tensor(r, dtype=torch.float32) + self.gamma * next_q * not_term
        loss = nn.functional.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        return loss.item()
    
    def train(self, timesteps, learning_starts=1_000):
        obs, _ = self.env.reset()
        episode_reward = 0
        rewards = deque(maxlen=100)

        for _ in range(timesteps):
            a = self.act(obs)
            obs2, r, terminated, truncated, _ = self.env.step(a)
            self.buffer.append((obs, a, r, obs2, terminated))
            episode_reward += r
            obs = obs2

            if terminated or truncated:
                rewards.append(episode_reward)
                episode_reward = 0
                obs, _ = self.env.reset()

            self.step += 1
            if self.step >= learning_starts and len(self.buffer) >= self.minibatch:
                loss = self.learn()
                if self.step % 100 == 0:
                    mean_reward = np.mean(rewards) if rewards else float("nan")
                    print(f"step {self.step} | loss {loss:.4f} | mean reward {mean_reward:.2f}")

            if self.step % self.C == 0:
                self.q_target.load_state_dict(self.q.state_dict())
            self.epsilon = max(0.05, 1.0 - 0.95 * self.step / 50_000)

    def save(self, path="dqn.pt"):
        torch.save({
            "q": self.q.state_dict(),
            "q_target": self.q_target.state_dict(),
            "opt": self.opt.state_dict(),
            "epsilon": self.epsilon,
            "step": self.step,
        }, path)

    def load(self, path="dqn.pt"):
        ckpt = torch.load(path, map_location="cpu")
        self.q.load_state_dict(ckpt["q"])
        self.q_target.load_state_dict(ckpt["q_target"])
        self.opt.load_state_dict(ckpt["opt"])
        self.epsilon = ckpt["epsilon"]
        self.step = ckpt["step"]
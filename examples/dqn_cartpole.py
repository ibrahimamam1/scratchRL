import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import gymnasium as gym
from gymnasium.wrappers import FlattenObservation
from algorithms.dqn import DQN


def eval(model, env, episodes=5, epsilon=0.0):
    old_eps = model.epsilon
    model.epsilon = epsilon
    try:
        for ep in range(episodes):
            obs, _ = env.reset()
            total_reward = 0
            done = False
            while not done:
                action = model.act(obs)
                obs, r, terminated, truncated, _ = env.step(action)
                total_reward += r
                done = terminated or truncated
            print(f"episode {ep + 1} | reward {total_reward:.2f}")
    finally:
        model.epsilon = old_eps


env = FlattenObservation(gym.make("CartPole-v1"))
model = DQN(env)
model.train(500_000)
model.save("cartpole_dqn.pt")

eval_env = FlattenObservation(gym.make("CartPole-v1", render_mode="human"))
eval(model, eval_env)
eval_env.close()
env.close()

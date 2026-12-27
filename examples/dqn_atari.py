import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))


import gymnasium as gym
import ale_py
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
from algorithms.dqn_atari import DQNAtari

gym.register_envs(ale_py)
env = gym.make("ALE/Breakout-v5", frameskip=1, render_mode="human")
env = AtariPreprocessing(env, frame_skip=4)
env = FrameStackObservation(env, 4)

model = DQNAtari(env)
#model.train()
#model.save("./pong.pt")

model.load("dqn.pt")


def eval(model, env, episodes=5, epsilon=0.05):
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


eval(model, env)
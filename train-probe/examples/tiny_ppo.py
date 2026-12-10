#!/usr/bin/env python3
"""A minute of reinforcement learning, to try the training apps: PPO
learns to balance a pole.

    train-wrap python tiny_ppo.py

Needs stable-baselines3 and gymnasium. It runs on the CPU.
"""

import torch
from stable_baselines3 import PPO

# A network this small is slower on many threads than on one.
torch.set_num_threads(1)

PPO("MlpPolicy", "CartPole-v1", n_steps=1024, verbose=1, device="cpu").learn(total_timesteps=60000)

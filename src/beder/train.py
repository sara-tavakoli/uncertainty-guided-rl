from __future__ import annotations

import csv
import json
import os
import time
from dataclasses import asdict

import gymnasium as gym
import numpy as np
import torch

from .agent import Agent, AgentConfig
from .utils import set_seed


def run(config: AgentConfig, out_dir: str) -> dict:
    """Run one training experiment and write eval.csv, episodes.csv, meta.json to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    torch.set_num_threads(1)
    set_seed(config.seed)

    env = gym.make(config.env_id)
    eval_env = gym.make(config.env_id)
    env.reset(seed=config.seed)
    env.action_space.seed(config.seed)
    eval_env.reset(seed=config.seed + 10_000)

    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    agent = Agent(config, obs_dim, n_actions)

    episode_rows = []
    eval_rows = []

    state, _ = env.reset()
    agent.new_episode()
    ep_return = 0.0
    ep_len = 0
    ep_idx = 0
    start_time = time.time()

    for global_step in range(1, config.total_steps + 1):
        action = agent.select_action(state, global_step, training=True)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        agent.store_transition(state, action, reward, next_state, terminated)
        state = next_state
        ep_return += reward
        ep_len += 1

        if global_step % config.train_freq == 0:
            agent.train_step(global_step)

        if done:
            episode_rows.append({"step": global_step, "episode": ep_idx, "return": ep_return, "length": ep_len})
            ep_idx += 1
            state, _ = env.reset()
            agent.new_episode()
            ep_return = 0.0
            ep_len = 0

        if global_step % config.eval_freq == 0:
            mean_return = agent.evaluate(eval_env, config.eval_episodes)
            eval_rows.append({"step": global_step, "mean_return": mean_return})

    wall_time = time.time() - start_time

    with open(os.path.join(out_dir, "episodes.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "episode", "return", "length"])
        writer.writeheader()
        writer.writerows(episode_rows)

    with open(os.path.join(out_dir, "eval.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "mean_return"])
        writer.writeheader()
        writer.writerows(eval_rows)

    meta = asdict(config)
    meta["wall_time_sec"] = wall_time
    meta["num_episodes"] = ep_idx
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    env.close()
    eval_env.close()
    return meta

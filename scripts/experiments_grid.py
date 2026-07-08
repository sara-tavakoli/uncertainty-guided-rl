"""Defines every (environment, method) experiment config used in the study."""

from dataclasses import replace

from beder.agent import AgentConfig

SEEDS = [0, 1, 2, 3, 4]

ENV_SETTINGS = {
    "CartPole-v1": dict(
        total_steps=40_000, eval_freq=2_000, epsilon_decay_steps=8_000, beta_blend_anneal_steps=20_000
    ),
    "MountainCar-v0": dict(
        total_steps=100_000, eval_freq=5_000, epsilon_decay_steps=20_000, beta_blend_anneal_steps=50_000
    ),
    "Acrobot-v1": dict(
        total_steps=60_000, eval_freq=3_000, epsilon_decay_steps=12_000, beta_blend_anneal_steps=30_000
    ),
}

# name -> AgentConfig overrides, applied on top of the per-env base settings
MAIN_METHODS = {
    "dqn": dict(k_heads=1, use_prior=False, priority_mode="uniform", action_selection="epsilon_greedy"),
    "per_dqn": dict(k_heads=1, use_prior=False, priority_mode="td", action_selection="epsilon_greedy"),
    "bootstrapped_dqn": dict(
        k_heads=5, use_prior=True, priority_mode="uniform", action_selection="thompson"
    ),
    "beder": dict(k_heads=5, use_prior=True, priority_mode="blend_anneal", action_selection="thompson"),
}

# Ablations run only on MountainCar-v0, the sparse-reward environment where
# exploration/replay design choices matter most. Each dict is a full override
# set built from the "beder" base config.
ABLATION_METHODS = {
    "beder_td_only": dict(priority_mode="td"),
    "beder_disagreement_only": dict(priority_mode="disagreement"),
    "beder_blend_fixed_mid": dict(priority_mode="blend_anneal", beta_blend_start=0.5, beta_blend_end=0.5),
    "beder_k2": dict(k_heads=2),
    "beder_k3": dict(k_heads=3),
    "beder_k10": dict(k_heads=10),
    "beder_no_prior": dict(use_prior=False),
    "beder_epsilon_greedy": dict(action_selection="epsilon_greedy"),
}


def build_config(env_id: str, method_overrides: dict, seed: int) -> AgentConfig:
    base = dict(env_id=env_id, seed=seed, **ENV_SETTINGS[env_id])
    base.update(method_overrides)
    return AgentConfig(**base)


def main_experiments():
    """Yields (env_id, method_name, seed, config) for the 4-method x 3-env comparison."""
    for env_id in ENV_SETTINGS:
        for method_name, overrides in MAIN_METHODS.items():
            for seed in SEEDS:
                yield env_id, method_name, seed, build_config(env_id, overrides, seed)


def ablation_experiments():
    """Yields (env_id, method_name, seed, config) for the MountainCar ablation studies."""
    env_id = "MountainCar-v0"
    beder_base = dict(MAIN_METHODS["beder"])
    for method_name, overrides in ABLATION_METHODS.items():
        merged = dict(beder_base)
        merged.update(overrides)
        for seed in SEEDS:
            yield env_id, method_name, seed, build_config(env_id, merged, seed)


def all_experiments():
    yield from main_experiments()
    yield from ablation_experiments()

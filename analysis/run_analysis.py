import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from aggregate import build_main_comparison_table, build_ablation_table  # noqa: E402
from plots import main as make_plots  # noqa: E402

MAIN_METHODS = ["dqn", "per_dqn", "bootstrapped_dqn", "beder"]
ABLATION_METHODS = [
    "beder_td_only",
    "beder_disagreement_only",
    "beder_blend_fixed_mid",
    "beder_k2",
    "beder_k3",
    "beder_k10",
    "beder_no_prior",
    "beder_epsilon_greedy",
    "beder",
]
ENVS = ["CartPole-v1", "MountainCar-v0", "Acrobot-v1"]


def main():
    df_main, stats_main = build_main_comparison_table(ENVS, MAIN_METHODS)
    print("=== Main comparison ===")
    print(df_main.to_string(index=False))

    df_abl, stats_abl = build_ablation_table(ABLATION_METHODS)
    print("\n=== Ablations (MountainCar-v0) ===")
    print(df_abl.to_string(index=False))

    make_plots()

    print("\n=== Significance vs. BEDER (main comparison, final performance) ===")
    for env, methods in stats_main.items():
        for method, tests in methods.items():
            p = tests["final"]["welch_p"]
            print(f"{env:16s} beder vs {method:20s} welch p={p:.4f}")

    print("\n=== Significance vs. BEDER (ablations, final performance) ===")
    for method, tests in stats_abl.items():
        p = tests["final"]["welch_p"]
        print(f"beder vs {method:24s} welch p={p:.4f}")


if __name__ == "__main__":
    main()

import os

import matplotlib.pyplot as plt
import numpy as np

from aggregate import load_eval_curves, mean_and_ci
from style import (
    CATEGORICAL_ORDER,
    INK_SECONDARY,
    METHOD_COLORS,
    METHOD_LABELS,
    apply_base_style,
    style_axis,
)

FIG_ROOT = os.path.join(os.path.dirname(__file__), "..", "results", "figures")


def _plot_curve(ax, steps, mean, ci95, color, label):
    ax.plot(steps, mean, color=color, linewidth=2.0, label=label, zorder=3)
    ax.fill_between(steps, mean - ci95, mean + ci95, color=color, alpha=0.15, linewidth=0, zorder=2)
    return steps[-1], mean[-1]


def _place_end_labels(ax, entries):
    """entries: list of (x_end, y_end, label, color). Nudges apart labels that would collide."""
    if not entries:
        return
    y0, y1 = ax.get_ylim()
    min_gap = 0.06 * (y1 - y0)
    ordered = sorted(entries, key=lambda e: e[1], reverse=True)
    placed = []
    for x_end, y_end, label, color in ordered:
        y_placed = y_end if not placed else min(y_end, placed[-1] - min_gap)
        placed.append(y_placed)
        ax.annotate(
            label,
            xy=(x_end, y_end),
            xytext=(8, y_placed - y_end),
            textcoords="offset points",
            va="center",
            color=color,
            fontsize=9,
            fontweight="bold",
        )


def _finish_axes(ax, title, ylabel):
    ax.set_title(title)
    ax.set_xlabel("Environment steps", color=INK_SECONDARY)
    ax.set_ylabel(ylabel, color=INK_SECONDARY)
    style_axis(ax)
    ax.legend(loc="lower right", fontsize=8.5)


def plot_main_comparison(env_id: str, methods: list[str]):
    apply_base_style()
    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=150)
    end_labels = []
    for method in methods:
        curves = load_eval_curves("main", env_id, method)
        if not curves:
            continue
        steps, mean, ci95, _ = mean_and_ci(curves)
        color = METHOD_COLORS[method]
        x_end, y_end = _plot_curve(ax, steps, mean, ci95, color, METHOD_LABELS[method])
        end_labels.append((x_end, y_end, METHOD_LABELS[method], color))

    ax.margins(x=0.18)
    _finish_axes(ax, f"{env_id}: evaluation return vs. training steps", "Mean evaluation return (5 greedy episodes)")
    _place_end_labels(ax, end_labels)
    fig.tight_layout()
    os.makedirs(FIG_ROOT, exist_ok=True)
    fig.savefig(os.path.join(FIG_ROOT, f"main_{env_id}.png"))
    plt.close(fig)


def plot_ablation(name: str, title: str, methods: list[str], labels: dict, groups: dict):
    """groups: method -> 'main' or 'ablation' (which raw results subfolder it lives in)."""
    apply_base_style()
    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=150)
    end_labels = []
    for method, color in zip(methods, CATEGORICAL_ORDER):
        curves = load_eval_curves(groups[method], "MountainCar-v0", method)
        if not curves:
            continue
        steps, mean, ci95, _ = mean_and_ci(curves)
        x_end, y_end = _plot_curve(ax, steps, mean, ci95, color, labels[method])
        end_labels.append((x_end, y_end, labels[method], color))

    ax.margins(x=0.22)
    _finish_axes(ax, title, "Mean evaluation return (5 greedy episodes)")
    _place_end_labels(ax, end_labels)
    fig.tight_layout()
    os.makedirs(FIG_ROOT, exist_ok=True)
    fig.savefig(os.path.join(FIG_ROOT, f"ablation_{name}.png"))
    plt.close(fig)


def main():
    main_methods = ["dqn", "per_dqn", "bootstrapped_dqn", "beder"]
    for env_id in ["CartPole-v1", "MountainCar-v0", "Acrobot-v1"]:
        plot_main_comparison(env_id, main_methods)

    plot_ablation(
        "priority_signal",
        "MountainCar-v0: replay priority signal ablation",
        ["beder_td_only", "beder_disagreement_only", "beder_blend_fixed_mid", "beder"],
        {
            "beder_td_only": "TD-error only",
            "beder_disagreement_only": "Disagreement only",
            "beder_blend_fixed_mid": "Fixed 50/50 blend",
            "beder": "Annealed blend (ours)",
        },
        {
            "beder_td_only": "ablation",
            "beder_disagreement_only": "ablation",
            "beder_blend_fixed_mid": "ablation",
            "beder": "main",
        },
    )

    plot_ablation(
        "ensemble_size",
        "MountainCar-v0: ensemble size ablation",
        ["beder_k2", "beder_k3", "beder", "beder_k10"],
        {"beder_k2": "K=2", "beder_k3": "K=3", "beder": "K=5 (ours)", "beder_k10": "K=10"},
        {"beder_k2": "ablation", "beder_k3": "ablation", "beder": "main", "beder_k10": "ablation"},
    )

    plot_ablation(
        "prior_functions",
        "MountainCar-v0: randomized prior functions ablation",
        ["beder_no_prior", "beder"],
        {"beder_no_prior": "No prior functions", "beder": "With prior functions (ours)"},
        {"beder_no_prior": "ablation", "beder": "main"},
    )

    plot_ablation(
        "action_selection",
        "MountainCar-v0: action-selection ablation",
        ["beder_epsilon_greedy", "beder"],
        {"beder_epsilon_greedy": "Epsilon-greedy (mean-Q)", "beder": "Thompson (per-episode head)"},
        {"beder_epsilon_greedy": "ablation", "beder": "main"},
    )

    print(f"Saved figures to {FIG_ROOT}")


if __name__ == "__main__":
    main()

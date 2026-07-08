"""Shared matplotlib styling: validated categorical palette, fixed hue order, thin marks."""

import matplotlib as mpl

CATEGORICAL = {
    "blue": "#2a78d6",
    "aqua": "#1baf7a",
    "yellow": "#eda100",
    "green": "#008300",
    "violet": "#4a3aa7",
    "red": "#e34948",
    "magenta": "#e87ba4",
    "orange": "#eb6834",
}
CATEGORICAL_ORDER = list(CATEGORICAL.values())

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"

# Fixed method -> color assignment, used consistently across every figure.
METHOD_COLORS = {
    "dqn": CATEGORICAL["blue"],
    "per_dqn": CATEGORICAL["aqua"],
    "bootstrapped_dqn": CATEGORICAL["yellow"],
    "beder": CATEGORICAL["green"],
}
METHOD_LABELS = {
    "dqn": "DQN",
    "per_dqn": "PER-DQN",
    "bootstrapped_dqn": "Bootstrapped DQN",
    "beder": "BEDER (ours)",
}


def apply_base_style():
    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": BASELINE,
            "axes.labelcolor": INK_SECONDARY,
            "text.color": INK_PRIMARY,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "grid.color": GRIDLINE,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK_PRIMARY,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
        }
    )


def style_axis(ax):
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)

from __future__ import annotations

import copy

import torch
import torch.nn as nn


class _MLP(nn.Module):
    """Trunk + K independent linear heads, one Q-vector per head."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_size: int, k_heads: int):
        super().__init__()
        self.k_heads = k_heads
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.heads = nn.ModuleList(
            [nn.Linear(hidden_size, n_actions) for _ in range(k_heads)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.trunk(x)
        # (K, batch, n_actions)
        return torch.stack([head(feats) for head in self.heads], dim=0)


class EnsembleQNetwork(nn.Module):
    """K-head bootstrapped Q-network with optional frozen randomized prior functions.

    Randomized prior functions (Osband et al., 2018) add the output of an untrained,
    frozen network of identical architecture to each head, scaled by `prior_scale`.
    This keeps heads meaningfully diverse (and thus disagreement a useful uncertainty
    signal) even after the trainable heads start to agree on well-visited states.
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_size: int = 64,
        k_heads: int = 1,
        use_prior: bool = False,
        prior_scale: float = 1.0,
    ):
        super().__init__()
        self.k_heads = k_heads
        self.use_prior = use_prior
        self.prior_scale = prior_scale
        self.trainable = _MLP(obs_dim, n_actions, hidden_size, k_heads)
        if use_prior:
            self.prior = _MLP(obs_dim, n_actions, hidden_size, k_heads)
            for p in self.prior.parameters():
                p.requires_grad_(False)
        else:
            self.prior = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.trainable(x)
        if self.use_prior:
            with torch.no_grad():
                prior_q = self.prior(x)
            q = q + self.prior_scale * prior_q
        return q

    def clone_target(self) -> "EnsembleQNetwork":
        target = copy.deepcopy(self)
        for p in target.parameters():
            p.requires_grad_(False)
        return target

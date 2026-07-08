from __future__ import annotations

import numpy as np

from .utils import RunningMax


class SumTree:
    """Array-backed binary sum tree for O(log n) proportional sampling and updates."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.write_ptr = 0
        self.size = 0

    def _propagate(self, idx: int, change: float) -> None:
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def update(self, data_idx: int, priority: float) -> None:
        idx = data_idx + self.capacity - 1
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def add(self, priority: float) -> int:
        data_idx = self.write_ptr
        self.update(data_idx, priority)
        self.write_ptr = (self.write_ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return data_idx

    def total(self) -> float:
        return self.tree[0]

    def get(self, cumsum: float) -> int:
        idx = 0
        while True:
            left = 2 * idx + 1
            right = left + 1
            if left >= len(self.tree):
                break
            if cumsum <= self.tree[left]:
                idx = left
            else:
                cumsum -= self.tree[left]
                idx = right
        return idx - (self.capacity - 1)


class ReplayBuffer:
    """Replay buffer supporting uniform, TD-error, disagreement, or blended-priority sampling.

    `priority_mode` in {"uniform", "td", "disagreement", "blend_anneal"}.
    For "blend_anneal", the caller supplies a time-varying `beta_blend` in [0, 1]
    weighting normalized TD-error vs. normalized ensemble disagreement:
        combined = beta_blend * norm_td + (1 - beta_blend) * norm_dis
    TD-error and disagreement are normalized by a running max of each signal so the
    two scales are comparable before blending.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        k_heads: int,
        bootstrap_p: float = 1.0,
        priority_mode: str = "uniform",
        alpha: float = 0.6,
        beta_is_schedule=None,
        eps: float = 1e-3,
    ):
        self.capacity = capacity
        self.k_heads = k_heads
        self.bootstrap_p = bootstrap_p
        self.priority_mode = priority_mode
        self.alpha = alpha
        self.beta_is_schedule = beta_is_schedule
        self.eps = eps

        self.states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.next_states = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.float32)
        self.masks = np.ones((capacity, k_heads), dtype=np.float32)

        self.prioritized = priority_mode != "uniform"
        if self.prioritized:
            self.tree = SumTree(capacity)
            self.max_priority = 1.0
        self.running_max_td = RunningMax()
        self.running_max_dis = RunningMax()

        self.write_ptr = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    def add(self, state, action, reward, next_state, done) -> None:
        idx = self.write_ptr
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = float(done)
        if self.k_heads > 1 and self.bootstrap_p < 1.0:
            self.masks[idx] = np.random.binomial(1, self.bootstrap_p, size=self.k_heads).astype(
                np.float32
            )
        else:
            self.masks[idx] = 1.0

        if self.prioritized:
            self.tree.add(self.max_priority)

        self.write_ptr = (self.write_ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, global_step: int):
        if self.prioritized:
            indices = np.zeros(batch_size, dtype=np.int64)
            segment = self.tree.total() / batch_size
            for i in range(batch_size):
                low, high = segment * i, segment * (i + 1)
                cumsum = np.random.uniform(low, high)
                indices[i] = self.tree.get(cumsum)
            priorities = self.tree.tree[indices + self.tree.capacity - 1]
            probs = priorities / self.tree.total()
            beta_is = self.beta_is_schedule.value(global_step) if self.beta_is_schedule else 1.0
            is_weights = (self.size * probs) ** (-beta_is)
            is_weights /= is_weights.max()
        else:
            indices = np.random.randint(0, self.size, size=batch_size)
            is_weights = np.ones(batch_size, dtype=np.float32)

        batch = (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
            self.masks[indices],
            indices,
            is_weights.astype(np.float32),
        )
        return batch

    def update_priorities(
        self, indices: np.ndarray, td_errors: np.ndarray, disagreements: np.ndarray, beta_blend: float
    ) -> None:
        if not self.prioritized:
            return
        td_errors = np.abs(td_errors)
        disagreements = np.abs(disagreements)
        self.running_max_td.update(td_errors)
        self.running_max_dis.update(disagreements)

        if self.priority_mode == "td":
            score = td_errors
        elif self.priority_mode == "disagreement":
            score = disagreements
        elif self.priority_mode == "blend_anneal":
            norm_td = self.running_max_td.normalize(td_errors)
            norm_dis = self.running_max_dis.normalize(disagreements)
            score = beta_blend * norm_td + (1 - beta_blend) * norm_dis
        else:
            raise ValueError(f"Unknown priority_mode {self.priority_mode}")

        priorities = (score + self.eps) ** self.alpha
        for idx, p in zip(indices, priorities):
            self.tree.update(int(idx), float(p))
        self.max_priority = max(self.max_priority, float(priorities.max()))

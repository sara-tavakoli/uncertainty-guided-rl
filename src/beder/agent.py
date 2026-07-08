from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .networks import EnsembleQNetwork
from .replay_buffer import ReplayBuffer
from .utils import LinearSchedule


@dataclass
class AgentConfig:
    env_id: str = "CartPole-v1"
    seed: int = 0

    # architecture / ensemble
    hidden_size: int = 64
    k_heads: int = 1
    use_prior: bool = False
    prior_scale: float = 1.0
    bootstrap_p: float = 0.8

    # exploration / action selection
    action_selection: str = "epsilon_greedy"  # or "thompson"
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 10_000

    # replay
    buffer_capacity: int = 50_000
    priority_mode: str = "uniform"  # uniform | td | disagreement | blend_anneal
    per_alpha: float = 0.6
    per_beta_is_start: float = 0.4
    per_beta_is_end: float = 1.0
    beta_blend_start: float = 0.2
    beta_blend_end: float = 0.8
    beta_blend_anneal_steps: int = 20_000

    # optimization
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    warmup_steps: int = 1_000
    train_freq: int = 4
    target_update_freq: int = 500
    double_dqn: bool = True
    grad_clip: float = 10.0

    # schedule
    total_steps: int = 40_000
    eval_freq: int = 2_000
    eval_episodes: int = 5


class Agent:
    def __init__(self, config: AgentConfig, obs_dim: int, n_actions: int):
        self.cfg = config
        self.obs_dim = obs_dim
        self.n_actions = n_actions

        self.online = EnsembleQNetwork(
            obs_dim, n_actions, config.hidden_size, config.k_heads, config.use_prior, config.prior_scale
        )
        self.target = self.online.clone_target()
        self.optimizer = torch.optim.Adam(self.online.trainable.parameters(), lr=config.lr)

        beta_is_schedule = LinearSchedule(
            config.per_beta_is_start, config.per_beta_is_end, config.total_steps
        )
        self.buffer = ReplayBuffer(
            capacity=config.buffer_capacity,
            obs_dim=obs_dim,
            k_heads=config.k_heads,
            bootstrap_p=config.bootstrap_p,
            priority_mode=config.priority_mode,
            alpha=config.per_alpha,
            beta_is_schedule=beta_is_schedule,
        )
        self.epsilon_schedule = LinearSchedule(
            config.epsilon_start, config.epsilon_end, config.epsilon_decay_steps
        )
        self.beta_blend_schedule = LinearSchedule(
            config.beta_blend_start, config.beta_blend_end, config.beta_blend_anneal_steps
        )
        self.active_head = 0
        self.new_episode()

    def new_episode(self) -> None:
        if self.cfg.action_selection == "thompson" and self.cfg.k_heads > 1:
            self.active_head = np.random.randint(self.cfg.k_heads)
        else:
            self.active_head = 0

    @torch.no_grad()
    def select_action(self, state: np.ndarray, global_step: int, training: bool = True) -> int:
        state_t = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        q = self.online(state_t)  # (K, 1, n_actions)

        if training and self.cfg.action_selection == "epsilon_greedy":
            epsilon = self.epsilon_schedule.value(global_step)
            if np.random.rand() < epsilon:
                return int(np.random.randint(self.n_actions))
            q_mean = q.mean(dim=0).squeeze(0)
            return int(torch.argmax(q_mean).item())

        if training and self.cfg.action_selection == "thompson" and self.cfg.k_heads > 1:
            q_head = q[self.active_head].squeeze(0)
            return int(torch.argmax(q_head).item())

        # greedy evaluation: average across heads
        q_mean = q.mean(dim=0).squeeze(0)
        return int(torch.argmax(q_mean).item())

    def store_transition(self, s, a, r, s2, done) -> None:
        self.buffer.add(s, a, r, s2, done)

    def train_step(self, global_step: int):
        if len(self.buffer) < max(self.cfg.warmup_steps, self.cfg.batch_size):
            return None

        states, actions, rewards, next_states, dones, masks, indices, is_weights = self.buffer.sample(
            self.cfg.batch_size, global_step
        )
        states_t = torch.as_tensor(states, dtype=torch.float32)
        actions_t = torch.as_tensor(actions, dtype=torch.int64)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32)
        next_states_t = torch.as_tensor(next_states, dtype=torch.float32)
        dones_t = torch.as_tensor(dones, dtype=torch.float32)
        masks_t = torch.as_tensor(masks, dtype=torch.float32)
        is_weights_t = torch.as_tensor(is_weights, dtype=torch.float32)

        k = self.cfg.k_heads
        q_all = self.online(states_t)  # (K, B, A)
        q_taken = q_all.gather(2, actions_t.view(1, -1, 1).expand(k, -1, 1)).squeeze(2)  # (K, B)

        with torch.no_grad():
            next_q_online = self.online(next_states_t)  # (K, B, A)
            next_q_target = self.target(next_states_t)  # (K, B, A)
            if self.cfg.double_dqn:
                next_actions = next_q_online.argmax(dim=2, keepdim=True)  # (K, B, 1)
            else:
                next_actions = next_q_target.argmax(dim=2, keepdim=True)
            next_q = next_q_target.gather(2, next_actions).squeeze(2)  # (K, B)
            targets = rewards_t.unsqueeze(0) + self.cfg.gamma * (1 - dones_t.unsqueeze(0)) * next_q

        td_errors = targets - q_taken  # (K, B)
        per_head_loss = F.smooth_l1_loss(q_taken, targets, reduction="none")  # (K, B)
        masked_loss = per_head_loss * masks_t.T
        weighted_loss = masked_loss * is_weights_t.unsqueeze(0)
        denom = masks_t.T.sum(dim=0).clamp(min=1.0)
        loss = (weighted_loss.sum(dim=0) / denom).mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.trainable.parameters(), self.cfg.grad_clip)
        self.optimizer.step()

        mean_td_error = td_errors.mean(dim=0).detach().numpy()  # (B,)
        disagreement = targets.var(dim=0, unbiased=False).detach().numpy()  # (B,)
        beta_blend = self.beta_blend_schedule.value(global_step)
        self.buffer.update_priorities(indices, mean_td_error, disagreement, beta_blend)

        if global_step % self.cfg.target_update_freq == 0:
            self.target.load_state_dict(self.online.state_dict())

        return {"loss": float(loss.item())}

    @torch.no_grad()
    def evaluate(self, env, episodes: int) -> float:
        returns = []
        for _ in range(episodes):
            state, _ = env.reset()
            done = False
            ep_return = 0.0
            while not done:
                action = self.select_action(state, global_step=0, training=False)
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                ep_return += reward
            returns.append(ep_return)
        return float(np.mean(returns))

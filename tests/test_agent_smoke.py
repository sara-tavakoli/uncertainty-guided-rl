import gymnasium as gym

from beder.agent import Agent, AgentConfig


def _make_config(**overrides) -> AgentConfig:
    base = dict(
        env_id="CartPole-v1",
        total_steps=200,
        warmup_steps=20,
        batch_size=8,
        buffer_capacity=500,
        eval_freq=100,
        eval_episodes=1,
        target_update_freq=20,
    )
    base.update(overrides)
    return AgentConfig(**base)


def _run_smoke(config: AgentConfig):
    env = gym.make(config.env_id)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent = Agent(config, obs_dim, n_actions)

    state, _ = env.reset(seed=0)
    agent.new_episode()
    for step in range(1, config.total_steps + 1):
        action = agent.select_action(state, step, training=True)
        next_state, reward, terminated, truncated, _ = env.step(action)
        agent.store_transition(state, action, reward, next_state, terminated)
        state = next_state
        if step % config.train_freq == 0:
            agent.train_step(step)
        if terminated or truncated:
            state, _ = env.reset()
            agent.new_episode()
    return agent


def test_vanilla_dqn_smoke_runs_without_error():
    config = _make_config(k_heads=1, priority_mode="uniform", action_selection="epsilon_greedy")
    _run_smoke(config)


def test_per_dqn_smoke_runs_without_error():
    config = _make_config(k_heads=1, priority_mode="td", action_selection="epsilon_greedy")
    _run_smoke(config)


def test_bootstrapped_dqn_smoke_runs_without_error():
    config = _make_config(
        k_heads=5, use_prior=True, priority_mode="uniform", action_selection="thompson"
    )
    _run_smoke(config)


def test_beder_smoke_runs_without_error():
    config = _make_config(
        k_heads=5,
        use_prior=True,
        priority_mode="blend_anneal",
        action_selection="thompson",
        beta_blend_anneal_steps=100,
    )
    _run_smoke(config)


def test_agent_evaluate_returns_float():
    config = _make_config(k_heads=3, use_prior=True, priority_mode="blend_anneal")
    env = gym.make(config.env_id)
    agent = Agent(config, env.observation_space.shape[0], env.action_space.n)
    result = agent.evaluate(env, episodes=2)
    assert isinstance(result, float)

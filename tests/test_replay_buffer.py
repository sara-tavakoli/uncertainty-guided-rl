import numpy as np

from beder.replay_buffer import ReplayBuffer, SumTree


def test_sumtree_total_matches_sum_of_priorities():
    tree = SumTree(capacity=8)
    priorities = [1.0, 2.0, 3.0, 4.0]
    for p in priorities:
        tree.add(p)
    assert np.isclose(tree.total(), sum(priorities))


def test_sumtree_update_adjusts_total():
    tree = SumTree(capacity=4)
    for p in [1.0, 1.0, 1.0, 1.0]:
        tree.add(p)
    tree.update(2, 5.0)
    assert np.isclose(tree.total(), 1.0 + 1.0 + 5.0 + 1.0)


def test_sumtree_sampling_is_proportional():
    tree = SumTree(capacity=4)
    for p in [1.0, 1.0, 1.0, 97.0]:
        tree.add(p)
    counts = np.zeros(4)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        cumsum = rng.uniform(0, tree.total())
        counts[tree.get(cumsum)] += 1
    # index 3 has 97% of mass, should dominate samples
    assert counts[3] > 1800


def test_uniform_buffer_add_and_sample_shapes():
    buf = ReplayBuffer(capacity=100, obs_dim=3, k_heads=1, priority_mode="uniform")
    for i in range(10):
        buf.add(np.ones(3) * i, i % 2, 1.0, np.ones(3) * (i + 1), False)
    states, actions, rewards, next_states, dones, masks, indices, is_weights = buf.sample(4, global_step=0)
    assert states.shape == (4, 3)
    assert actions.shape == (4,)
    assert masks.shape == (4, 1)
    assert np.all(is_weights == 1.0)


def test_prioritized_buffer_respects_updated_priorities():
    buf = ReplayBuffer(capacity=8, obs_dim=2, k_heads=1, priority_mode="td", alpha=1.0)
    for i in range(8):
        buf.add(np.zeros(2), 0, 0.0, np.zeros(2), False)
    # Make transition 5 have a huge TD-error -> should dominate future sampling
    buf.update_priorities(np.array([5]), np.array([100.0]), np.array([0.0]), beta_blend=1.0)
    counts = np.zeros(8)
    for _ in range(500):
        _, _, _, _, _, _, indices, _ = buf.sample(1, global_step=0)
        counts[indices[0]] += 1
    assert counts[5] > 400


def test_blend_anneal_uses_disagreement_when_beta_zero():
    buf = ReplayBuffer(capacity=4, obs_dim=2, k_heads=2, priority_mode="blend_anneal", alpha=1.0)
    for i in range(4):
        buf.add(np.zeros(2), 0, 0.0, np.zeros(2), False)
    buf.update_priorities(
        np.array([0, 1, 2, 3]),
        td_errors=np.array([0.0, 0.0, 0.0, 0.0]),
        disagreements=np.array([0.0, 0.0, 0.0, 10.0]),
        beta_blend=0.0,  # pure disagreement
    )
    counts = np.zeros(4)
    for _ in range(500):
        _, _, _, _, _, _, indices, _ = buf.sample(1, global_step=0)
        counts[indices[0]] += 1
    assert counts[3] > 400


def test_bootstrap_mask_shape_and_range():
    buf = ReplayBuffer(capacity=10, obs_dim=2, k_heads=5, bootstrap_p=0.5, priority_mode="uniform")
    buf.add(np.zeros(2), 0, 0.0, np.zeros(2), False)
    assert buf.masks[0].shape == (5,)
    assert set(np.unique(buf.masks[0])).issubset({0.0, 1.0})

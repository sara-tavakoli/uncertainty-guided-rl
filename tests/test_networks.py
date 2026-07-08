import torch

from beder.networks import EnsembleQNetwork


def test_forward_shape_single_head():
    net = EnsembleQNetwork(obs_dim=4, n_actions=2, hidden_size=16, k_heads=1)
    x = torch.randn(5, 4)
    q = net(x)
    assert q.shape == (1, 5, 2)


def test_forward_shape_multi_head():
    net = EnsembleQNetwork(obs_dim=4, n_actions=3, hidden_size=16, k_heads=5)
    x = torch.randn(7, 4)
    q = net(x)
    assert q.shape == (5, 7, 3)


def test_heads_disagree_with_random_init():
    net = EnsembleQNetwork(obs_dim=4, n_actions=2, hidden_size=16, k_heads=5)
    x = torch.randn(1, 4)
    q = net(x)
    variance = q.var(dim=0).sum().item()
    assert variance > 0.0


def test_prior_is_frozen():
    net = EnsembleQNetwork(obs_dim=4, n_actions=2, hidden_size=16, k_heads=3, use_prior=True)
    prior_params_before = [p.clone() for p in net.prior.parameters()]
    x = torch.randn(8, 4)
    loss = net(x).sum()
    loss.backward()
    for p in net.prior.parameters():
        assert p.grad is None
    for before, after in zip(prior_params_before, net.prior.parameters()):
        assert torch.allclose(before, after)


def test_clone_target_matches_and_is_detached():
    net = EnsembleQNetwork(obs_dim=4, n_actions=2, hidden_size=16, k_heads=2)
    target = net.clone_target()
    x = torch.randn(3, 4)
    assert torch.allclose(net(x), target(x))
    for p in target.parameters():
        assert not p.requires_grad

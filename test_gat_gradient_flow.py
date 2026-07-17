"""FIX-4 sanity check: verify GAT parameters receive non-None, non-zero
gradients from a simulated PPO actor loss path.

This script constructs the network components manually (no SUMO required)
and verifies the gradient flows through the live GAT forward pass into
the actor loss and then into GAT parameters.

Run:  python test_gat_gradient_flow.py
"""

import sys
import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, ".")
from mappo_project.networks import (
    ActorNetwork, CriticNetwork, HierarchicalGATAggregator,
    INTERSECTIONS, _TLS_INDEX, INTENT_SHARING_DIM,
)


def test_gat_gradient_flow():
    """Simulate the core of train_epoch's FIX-4 GAT forward pass and verify
    gradients flow from a mock actor loss through the GAT."""
    device = torch.device("cpu")
    n_agents = len(INTERSECTIONS)
    intent_dim = INTENT_SHARING_DIM
    state_dim = 20
    action_dim = 4

    tls_id = INTERSECTIONS[0]
    my_idx = _TLS_INDEX[tls_id]
    print(f"[TEST] tls_id={tls_id}  my_idx={my_idx}  n_agents={n_agents}")

    actor = ActorNetwork(state_dim, action_dim, intent_dim)
    gat = HierarchicalGATAggregator(intent_dim)
    gat_optimizer = torch.optim.Adam(gat.parameters(), lr=1e-4)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=3e-4)

    n_gat_params = sum(p.numel() for p in gat.parameters())
    print(f"  GAT has {n_gat_params} params in {len(list(gat.parameters()))} tensors")

    # Verify GAT grads are None before
    for i, p in enumerate(gat.parameters()):
        assert p.grad is None, f"GAT param {i} already has grad!"

    # Simulate one train_epoch batch (mimics the FIX-4 code path)
    batch_size = 16
    states = torch.randn(batch_size, state_dim)
    # Raw intent matrix: [batch, n_agents * intent_dim]
    global_intents = torch.randn(batch_size, n_agents * intent_dim)
    actions = torch.randint(0, action_dim, (batch_size, 1))
    advantages = torch.randn(batch_size)

    # === The exact code path from train_epoch (FIX-4) ===
    actor_optimizer.zero_grad()
    gat_optimizer.zero_grad()

    intent_matrices = global_intents.view(batch_size, n_agents, intent_dim)
    raw_self = intent_matrices[:, my_idx, :]
    agg_list = []
    for b in range(batch_size):
        out_b = gat(intent_matrices[b])
        agg_list.append(out_b[my_idx])
    combined = (raw_self + torch.stack(agg_list, dim=0)) / 2.0

    logits, _ = actor(states, combined)
    log_probs = torch.log_softmax(logits, dim=-1).gather(1, actions).squeeze(1)

    # Mock PPO surrogate loss
    old_log_probs = log_probs.detach() + 0.01 * torch.randn_like(log_probs)
    ratio = torch.exp(log_probs - old_log_probs)
    actor_loss = -(ratio * advantages).mean()

    actor_loss.backward()

    # Check GAT grads
    any_nonzero = False
    all_ok = True
    for i, p in enumerate(gat.parameters()):
        if p.grad is None:
            print(f"  X  GAT param {i}: grad is None")
            all_ok = False
        elif p.grad.abs().sum().item() == 0.0:
            print(f"  X  GAT param {i}: grad is all zeros")
            all_ok = False
        else:
            gnorm = p.grad.norm().item()
            any_nonzero = True
            print(f"  OK GAT param {i}: grad norm = {gnorm:.6e}")

    # Optimizer step should work
    actor_optimizer.step()
    gat_optimizer.step()
    print("  Optimizer steps completed without error")

    if all_ok and any_nonzero:
        print("\n[PASS] All GAT parameters received non-zero gradients "
              "from PPO actor loss path.")
        return True
    else:
        print("\n[FAIL] Some GAT parameters did not receive gradients.")
        return False


def test_loss_finiteness():
    """Verify the combined loss is finite with GAT in the graph."""
    device = torch.device("cpu")
    n_agents = len(INTERSECTIONS)
    intent_dim = INTENT_SHARING_DIM
    state_dim = 20
    action_dim = 4
    batch_size = 16

    actor = ActorNetwork(state_dim, action_dim, intent_dim)
    critic = CriticNetwork(state_dim, intent_dim)
    gat = HierarchicalGATAggregator(intent_dim)

    states = torch.randn(batch_size, state_dim)
    global_intents = torch.randn(batch_size, n_agents * intent_dim)
    actions = torch.randint(0, action_dim, (batch_size, 1))
    advantages = torch.randn(batch_size)
    returns = torch.randn(batch_size)
    old_lp = torch.randn(batch_size)
    old_vals = torch.randn(batch_size)

    # GAT forward (FIX-4 path)
    my_idx = _TLS_INDEX[INTERSECTIONS[0]]
    intent_matrices = global_intents.view(batch_size, n_agents, intent_dim)
    raw_self = intent_matrices[:, my_idx, :]
    agg_list = []
    for b in range(batch_size):
        out_b = gat(intent_matrices[b])
        agg_list.append(out_b[my_idx])
    combined = (raw_self + torch.stack(agg_list, dim=0)) / 2.0

    # Actor loss
    logits, _ = actor(states, combined)
    log_probs = torch.log_softmax(logits, dim=-1).gather(1, actions).squeeze(1)
    ratio = torch.exp(log_probs - old_lp)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 0.8, 1.2) * advantages
    entropy = -(torch.softmax(logits, dim=-1) *
                torch.log_softmax(logits, dim=-1)).sum(dim=1).mean()
    actor_loss = (-torch.min(surr1, surr2).mean() - 0.01 * entropy)

    # Critic loss (unchanged -- uses raw global_intents)
    values = critic(states, global_intents).squeeze(1)
    critic_loss = nn.functional.mse_loss(values, returns)

    loss = actor_loss + 0.5 * critic_loss
    loss.backward()

    assert torch.isfinite(loss), f"Loss is not finite: {loss}"
    print(f"[PASS] Combined loss = {loss.item():.4f} (finite)")
    return True


def test_critic_unchanged():
    """Verify CriticNetwork still accepts raw [n_agents * intent_dim]."""
    n_agents = len(INTERSECTIONS)
    intent_dim = INTENT_SHARING_DIM
    state_dim = 20
    batch_size = 8

    critic = CriticNetwork(state_dim, intent_dim)
    states = torch.randn(batch_size, state_dim)
    raw_gi = torch.randn(batch_size, n_agents * intent_dim)

    vals = critic(states, raw_gi)
    assert vals.shape == (batch_size, 1), f"Unexpected shape: {vals.shape}"
    assert torch.isfinite(vals).all(), "Critic output has non-finite values"
    print(f"[PASS] CriticNetwork accepts [batch, {n_agents * intent_dim}] "
          f"and returns [batch, 1]")
    return True


def test_flat_gat_gradient():
    """Verify FlatGATAggregator also receives gradients (if used)."""
    try:
        from mappo_project.networks import FlatGATAggregator
    except ImportError:
        print("[SKIP] FlatGATAggregator not available")
        return True

    intent_dim = INTENT_SHARING_DIM
    n_agents = len(INTERSECTIONS)
    batch_size = 16

    gat = FlatGATAggregator(intent_dim)
    n_params = sum(p.numel() for p in gat.parameters())
    if n_params == 0:
        print("[SKIP] FlatGATAggregator has no parameters")
        return True

    gat_optimizer = torch.optim.Adam(gat.parameters(), lr=1e-4)

    for p in gat.parameters():
        assert p.grad is None

    global_intents = torch.randn(batch_size, n_agents * intent_dim)
    my_idx = _TLS_INDEX[INTERSECTIONS[0]]
    intent_matrices = global_intents.view(batch_size, n_agents, intent_dim)
    raw_self = intent_matrices[:, my_idx, :]
    agg_list = []
    for b in range(batch_size):
        out_b = gat(intent_matrices[b])
        agg_list.append(out_b[my_idx])
    combined = (raw_self + torch.stack(agg_list, dim=0)) / 2.0

    mock_loss = combined.sum()
    gat_optimizer.zero_grad()
    mock_loss.backward()
    gat_optimizer.step()

    all_ok = True
    for i, p in enumerate(gat.parameters()):
        if p.grad is None or p.grad.abs().sum().item() == 0.0:
            print(f"  X  FlatGAT param {i}: no grad")
            all_ok = False
    if all_ok:
        print("[PASS] FlatGATAggregator receives gradients through combined path")
    return all_ok


if __name__ == "__main__":
    print("=" * 60)
    print("FIX-4 Sanity Checks: GAT Gradient Flow from PPO Loss")
    print("=" * 60)

    results = []
    for name, fn in [
        ("GAT gradient flow (Hierarchical)", test_gat_gradient_flow),
        ("GAT gradient flow (Flat)", test_flat_gat_gradient),
        ("Loss finiteness", test_loss_finiteness),
        ("Critic interface unchanged", test_critic_unchanged),
    ]:
        try:
            results.append((name, fn()))
        except Exception as e:
            print(f"\n[ERROR] {name} failed: {e}")
            import traceback; traceback.print_exc()
            results.append((name, False))

    print("\n" + "=" * 60)
    print("RESULTS:")
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")
    all_pass = all(r[1] for r in results)
    print(f"\n{'ALL TESTS PASSED' if all_pass else 'SOME TESTS FAILED'}")
    sys.exit(0 if all_pass else 1)

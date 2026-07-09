"""
kl_adaptive_lr.py
=================
KL-Adaptive Learning Rate Controller for MAPPO-PIS-GAT.

Adjusts per-parameter-group learning rates based on the KL divergence
between the old policy (before the PPO update) and the new policy (after).

Default hyperparameters (matching requirements):
    actor_lr   = 3e-4   (policy head)
    critic_lr  = 1e-3   (centralized critic)
    gat_lr     = 1e-4   (GAT / intent-aggregator layers)
    kl_target  = 0.02   (desired per-update KL)
    lr_min     = 1e-5
    lr_max     = 5e-4

Adjustment rule (standard adaptive-KL):
    KL > 1.5 * kl_target  →  lr *= 0.7   (policy drifting too far)
    KL < 0.5 * kl_target  →  lr *= 1.3   (policy changing too little)
    otherwise              →  lr unchanged

Usage (inside MAPPOAgent / train_epoch)
---------------------------------------
See `build_kl_adaptive_optimizer()` for constructing the combined
actor+critic+GAT optimizer with three separate parameter groups, and
`KLAdaptiveLRController` for the per-step adjustment logic.

Where to insert in the training loop
--------------------------------------
After every call to optimizer.step() inside train_epoch, compute the
KL divergence between old_log_probs and the freshly-computed log_probs,
then call controller.step(kl). That is:

    1. Before optimizer.zero_grad() — stash old_log_probs (already done
       via old_lp_t in train_epoch).
    2. After loss.backward() + optimizer.step() — recompute log_probs
       with the updated parameters (or reuse the just-computed ones from
       the forward pass) and call controller.step(kl).

The controller modifies optimizer param_group['lr'] in-place, so the
next mini-batch immediately picks up the adjusted rate.

Implementation notes
---------------------
* KL is computed as the mean over the batch of:
      KL(old || new) = Σ_a  π_old(a|s) · [log π_old(a|s) − log π_new(a|s)]
  For a discrete policy (Categorical), this equals:
      mean( (exp(old_log_p) * (old_log_p - new_log_p)).sum(-1) )
  but since we only have the selected-action log-prob pairs we use the
  approximate scalar estimator:
      KL ≈ mean(old_log_p − new_log_p)
  This is the same estimator used by OpenAI's PPO implementation and
  is suitable for early-stopping / LR control.

* The GAT optimizer is kept separate from the actor/critic optimizer
  (as in the original code). `KLAdaptiveLRController` can wrap either
  one or both; pass `include_gat=True` to also scale the GAT lr.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

# ---------------------------------------------------------------------------
# Default hyperparameters
# ---------------------------------------------------------------------------
KL_TARGET_DEFAULT   = 0.02
ACTOR_LR_DEFAULT    = 3e-4
CRITIC_LR_DEFAULT   = 1e-3
GAT_LR_DEFAULT      = 1e-4
LR_MIN              = 1e-5
LR_MAX              = 5e-4

# Adjustment multipliers
KL_HIGH_THRESHOLD   = 1.5   # KL > kl_target * this  →  reduce lr
KL_LOW_THRESHOLD    = 0.5   # KL < kl_target * this  →  increase lr
LR_DECREASE_FACTOR  = 0.7
LR_INCREASE_FACTOR  = 1.3


# ---------------------------------------------------------------------------
# KL estimator helpers
# ---------------------------------------------------------------------------

def compute_kl_divergence(
    old_log_probs: torch.Tensor,
    new_log_probs: torch.Tensor,
) -> float:
    """Approximate per-step KL divergence from selected-action log-probs.

    Uses the scalar estimator:
        KL ≈ mean(old_lp − new_lp)

    This is non-negative in expectation and tracks how much the policy has
    moved.  It matches the PPO early-stopping convention used by OpenAI.

    Parameters
    ----------
    old_log_probs : Tensor, shape (batch,)
        Log-probabilities of selected actions under the *old* policy
        (collected during rollout, i.e. `old_lp_t`).
    new_log_probs : Tensor, shape (batch,)
        Log-probabilities of the *same* actions re-evaluated under the
        current (updated) policy parameters.

    Returns
    -------
    float
        Scalar KL estimate.
    """
    with torch.no_grad():
        kl = (old_log_probs - new_log_probs).mean()
        return float(kl.item())


def compute_kl_from_logits(
    old_logits: torch.Tensor,
    new_logits: torch.Tensor,
) -> float:
    """Full distributional KL(old || new) from action logits.

    KL(old || new) = Σ_a  π_old(a) · (log π_old(a) − log π_new(a))

    More accurate than the scalar estimator but requires the full logit
    vector.  Use this variant if you want to monitor true distributional
    drift without the high-variance single-sample approximation.

    Parameters
    ----------
    old_logits, new_logits : Tensor, shape (batch, action_dim)

    Returns
    -------
    float
        Mean per-sample KL divergence.
    """
    with torch.no_grad():
        old_log_p = torch.log_softmax(old_logits.float(), dim=-1)
        new_log_p = torch.log_softmax(new_logits.float(), dim=-1)
        old_p     = old_log_p.exp()
        kl_per_sample = (old_p * (old_log_p - new_log_p)).sum(dim=-1)
        return float(kl_per_sample.mean().item())


# ---------------------------------------------------------------------------
# KL-Adaptive LR Controller
# ---------------------------------------------------------------------------

class KLAdaptiveLRController:
    """Adjusts optimizer learning rates based on observed KL divergence.

    Wraps one or more `torch.optim.Optimizer` objects.  After each PPO
    mini-batch update call `controller.step(kl)` to let the controller
    check whether the KL is within the target band and scale LRs if not.

    Parameters
    ----------
    optimizers : list of (optimizer, group_indices) tuples
        Each entry is (opt, [group_idx, ...]).  Only the listed param
        groups of each optimizer are scaled.  Use group_idx=None to scale
        all groups.
    kl_target : float
        Desired KL per update step.
    lr_min, lr_max : float
        Absolute clamps on the learning rate after any adjustment.
    decrease_factor : float
        Multiplier when KL is too high (< 1.0).
    increase_factor : float
        Multiplier when KL is too low (> 1.0).
    verbose : bool
        Print a message whenever the LR is adjusted.
    """

    def __init__(
        self,
        optimizers: List[Tuple[optim.Optimizer, Optional[List[int]]]],
        kl_target:       float = KL_TARGET_DEFAULT,
        lr_min:          float = LR_MIN,
        lr_max:          float = LR_MAX,
        decrease_factor: float = LR_DECREASE_FACTOR,
        increase_factor: float = LR_INCREASE_FACTOR,
        verbose:         bool  = False,
    ):
        self.optimizers      = optimizers
        self.kl_target       = kl_target
        self.lr_min          = lr_min
        self.lr_max          = lr_max
        self.decrease_factor = decrease_factor
        self.increase_factor = increase_factor
        self.verbose         = verbose

        # Diagnostics
        self.last_kl:     float = 0.0
        self.n_increased: int   = 0
        self.n_decreased: int   = 0
        self.n_unchanged: int   = 0

    # ------------------------------------------------------------------
    def step(self, kl: float, agent_id: str = "") -> str:
        """Check KL and update LRs if necessary.

        Parameters
        ----------
        kl : float
            KL divergence computed after the latest optimizer.step().
        agent_id : str, optional
            Label for verbose log messages (e.g. tls_id).

        Returns
        -------
        str
            One of "decreased", "increased", "unchanged".
        """
        self.last_kl = kl
        action = "unchanged"

        if kl > KL_HIGH_THRESHOLD * self.kl_target:
            factor = self.decrease_factor
            action = "decreased"
            self.n_decreased += 1
        elif kl < KL_LOW_THRESHOLD * self.kl_target:
            factor = self.increase_factor
            action = "increased"
            self.n_increased += 1
        else:
            self.n_unchanged += 1
            return action

        # Apply the factor to every targeted param group
        for opt, group_indices in self.optimizers:
            indices = group_indices if group_indices is not None \
                      else list(range(len(opt.param_groups)))
            for gi in indices:
                old_lr = opt.param_groups[gi]["lr"]
                new_lr = float(
                    max(self.lr_min,
                        min(self.lr_max, old_lr * factor))
                )
                opt.param_groups[gi]["lr"] = new_lr
                if self.verbose and new_lr != old_lr:
                    label = f"[{agent_id}] " if agent_id else ""
                    print(
                        f"  [KL-LR] {label}group={gi}  "
                        f"kl={kl:.5f}  kl_target={self.kl_target:.4f}  "
                        f"action={action}  "
                        f"lr: {old_lr:.2e} → {new_lr:.2e}",
                        flush=True,
                    )
        return action

    # ------------------------------------------------------------------
    def get_lrs(self) -> dict:
        """Return a snapshot of current LRs for logging / TensorBoard."""
        snapshot = {}
        for opt_idx, (opt, group_indices) in enumerate(self.optimizers):
            indices = group_indices if group_indices is not None \
                      else list(range(len(opt.param_groups)))
            for gi in indices:
                snapshot[f"opt{opt_idx}_group{gi}"] = opt.param_groups[gi]["lr"]
        return snapshot

    # ------------------------------------------------------------------
    def state_dict(self) -> dict:
        """Serialisable state for checkpointing."""
        return {
            "last_kl":     self.last_kl,
            "n_increased": self.n_increased,
            "n_decreased": self.n_decreased,
            "n_unchanged": self.n_unchanged,
            "kl_target":   self.kl_target,
            "lr_min":      self.lr_min,
            "lr_max":      self.lr_max,
            # LR snapshot at save time
            "lrs": self.get_lrs(),
        }

    def load_state_dict(self, sd: dict) -> None:
        """Restore counters (does NOT restore optimizer LRs — load those separately)."""
        self.last_kl     = sd.get("last_kl",     0.0)
        self.n_increased = sd.get("n_increased",  0)
        self.n_decreased = sd.get("n_decreased",  0)
        self.n_unchanged = sd.get("n_unchanged",  0)


# ---------------------------------------------------------------------------
# Convenience factory: build optimizer with three parameter groups
# ---------------------------------------------------------------------------

def build_kl_adaptive_optimizer(
    actor:          nn.Module,
    critic:         nn.Module,
    gat_aggregator: nn.Module,
    actor_lr:  float = ACTOR_LR_DEFAULT,
    critic_lr: float = CRITIC_LR_DEFAULT,
    gat_lr:    float = GAT_LR_DEFAULT,
) -> Tuple[optim.Adam, optim.Adam, "KLAdaptiveLRController"]:
    """Build separate actor/critic and GAT optimizers with KL-adaptive control.

    Returns three objects:
        actor_critic_opt  — Adam optimizer with two param groups:
                            group 0 = policy head (actor_lr)
                            group 1 = critic      (critic_lr)
        gat_opt           — Adam optimizer for GAT (gat_lr, group 0)
        kl_controller     — KLAdaptiveLRController wrapping both optimizers

    The controller scales all three groups independently when called.

    Notes
    -----
    The original codebase keeps actor_optimizer and critic_optimizer
    separate, and gat_optimizer is a third independent optimizer.
    This factory keeps that topology but adds the KL controller on top.
    If you prefer a single unified optimizer see the inline note below.
    """
    # -- Actor: feature net + action head + intent head ------------------
    actor_params = list(actor.parameters())

    # -- Critic parameters -----------------------------------------------
    critic_params = list(critic.parameters())

    # -- GAT aggregator --------------------------------------------------
    gat_params = list(gat_aggregator.parameters())
    if not gat_params:
        # Non-parametric aggregator (Mean / NoSharing) — use a dummy param
        # so the optimizer is still valid.
        _dummy = torch.zeros(1, requires_grad=True)
        gat_params = [_dummy]

    # Two separate optimizers to match the original code structure
    actor_opt  = optim.Adam(actor_params,  lr=actor_lr)
    critic_opt = optim.Adam(critic_params, lr=critic_lr)
    gat_opt    = optim.Adam(gat_params,    lr=gat_lr)

    # KL controller wraps all three optimizers; each has a single group (index 0)
    kl_ctrl = KLAdaptiveLRController(
        optimizers=[
            (actor_opt,  [0]),   # group 0 → actor lr
            (critic_opt, [0]),   # group 0 → critic lr
            (gat_opt,    [0]),   # group 0 → GAT lr
        ],
        kl_target       = KL_TARGET_DEFAULT,
        lr_min          = LR_MIN,
        lr_max          = LR_MAX,
        decrease_factor = LR_DECREASE_FACTOR,
        increase_factor = LR_INCREASE_FACTOR,
        verbose         = True,
    )

    return actor_opt, critic_opt, gat_opt, kl_ctrl

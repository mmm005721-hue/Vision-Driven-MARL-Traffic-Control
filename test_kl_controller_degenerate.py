"""
Sanity check for KLAdaptiveLRController degenerate-KL safeguards.

Feeds the controller a sequence of near-zero, zero, NaN, and negative KL
values and asserts that:
  1. LR never reaches lr_max within the test window.
  2. The consecutive-increase cap fires correctly.
  3. The deadband floor correctly suppresses LR increases.
  4. The degenerate guard (0/NaN/negative) works.

Expected: this script PASSES with the fixed controller and would FAIL
with the old unfixed controller (which had no deadband or cap).
"""
import math
import torch.optim as optim

from mappo_project.kl_adaptive_lr import (
    KLAdaptiveLRController,
    KL_TARGET_DEFAULT,
    LR_MIN, LR_MAX,
    KL_FLOOR_DEFAULT,
    MAX_CONSEC_INCREASES_DEFAULT,
)


def _make_controller(**kwargs):
    """Create a controller wrapping a single dummy optimizer."""
    dummy_param = torch.zeros(1, requires_grad=True)
    opt = optim.Adam([dummy_param], lr=3e-4)
    return KLAdaptiveLRController(
        optimizers=[(opt, None)],
        **kwargs,
    ), opt


import torch


def test_zero_nan_negative():
    """KL ∈ {0.0, -1.0, NaN} must never increase LR."""
    ctrl, opt = _make_controller(verbose=False)
    initial_lr = opt.param_groups[0]["lr"]

    bad_values = [0.0, -0.001, -1.0, float("nan"), 0.0, float("nan")]
    for kl in bad_values:
        action = ctrl.step(kl)
        assert action == "unchanged", f"Expected unchanged for kl={kl}, got {action}"
        assert opt.param_groups[0]["lr"] == initial_lr, \
            f"LR changed on degenerate kl={kl}"

    assert ctrl.n_degenerate == len(bad_values), \
        f"n_degenerate={ctrl.n_degenerate}, expected {len(bad_values)}"
    print("  PASS: zero/negative/negative guard")


def test_deadband_floor():
    """KL below kl_floor must be treated as unchanged, not increased."""
    kl_floor = 1e-4
    ctrl, opt = _make_controller(verbose=False, kl_floor=kl_floor)
    initial_lr = opt.param_groups[0]["lr"]

    # Feed values just below the floor — these should NOT increase LR
    below_floor = [kl_floor * 0.5, kl_floor * 0.9, 1e-5, 3e-6, 1e-7]
    for kl in below_floor:
        action = ctrl.step(kl)
        assert action == "unchanged", f"Expected unchanged for kl={kl} < floor, got {action}"

    assert opt.param_groups[0]["lr"] == initial_lr, \
        f"LR changed on below-floor kl; lr={opt.param_groups[0]['lr']}"
    assert ctrl.n_increased == 0, f"n_increased={ctrl.n_increased}, expected 0"
    print("  PASS: deadband floor")


def test_consecutive_increase_cap():
    """After max_consecutive_increases "increased" actions, cap fires."""
    ctrl, opt = _make_controller(
        verbose=False,
        max_consecutive_increases=MAX_CONSEC_INCREASES_DEFAULT,
    )

    # Feed KL values that are above kl_floor but below 0.5 * kl_target
    # to trigger the "increased" branch
    low_kl = KL_TARGET_DEFAULT * 0.3  # = 0.003, between floor and low threshold

    # First batch of increases should work up to the cap
    for i in range(MAX_CONSEC_INCREASES_DEFAULT):
        action = ctrl.step(low_kl)
        assert action == "increased", \
            f"Expected increased on batch {i+1}, got {action}"

    assert ctrl.consecutive_increases == MAX_CONSEC_INCREASES_DEFAULT, \
        f"consecutive_increases={ctrl.consecutive_increases}, expected {MAX_CONSEC_INCREASES_DEFAULT}"

    # Now the cap should fire — further increases must be refused
    for i in range(10):
        action = ctrl.step(low_kl)
        assert action == "unchanged", \
            f"Expected unchanged (cap) on batch {MAX_CONSEC_INCREASES_DEFAULT + i + 1}, got {action}"

    # A "decreased" event should reset the cap
    high_kl = KL_TARGET_DEFAULT * 2.0  # = 0.02, above high threshold
    action = ctrl.step(high_kl)
    assert action == "decreased", f"Expected decreased, got {action}"
    assert ctrl.consecutive_increases == 0, \
        f"consecutive_increases not reset after decrease: {ctrl.consecutive_increases}"

    # Now increases should work again
    action = ctrl.step(low_kl)
    assert action == "increased", f"Expected increased after cap reset, got {action}"
    print("  PASS: consecutive-increase cap")


def test_lr_never_reaches_max_with_near_zero():
    """
    Core invariant: feeding 50 near-zero KL values (simulating policy
    saturation) must NOT cause LR to reach lr_max.

    With the old unfixed controller (no deadband, no cap), 50 batches
    of kl=3e-06 would all hit the "increased" branch and drive lr to
    lr_max within ~10 batches (1.3^10 * 3e-4 > 5e-4).
    """
    ctrl, opt = _make_controller(verbose=False)
    initial_lr = opt.param_groups[0]["lr"]
    lr_at_max_count = 0

    # Simulate the exact KL trajectory the user observed in kl_diagnostics.csv:
    # starts small (3e-06) and stays there for the entire window.
    for step_idx in range(50):
        # Alternate between 3e-06, 1e-06, 0.0, and -0.0 (the exact
        # values observed in the user's CSV)
        kl_values = [3e-06, 1e-06, 0.0, -0.0, 5e-07]
        kl = kl_values[step_idx % len(kl_values)]
        ctrl.step(kl)

        current_lr = opt.param_groups[0]["lr"]
        if current_lr >= LR_MAX:
            lr_at_max_count += 1

    final_lr = opt.param_groups[0]["lr"]
    assert final_lr < LR_MAX, \
        f"LR reached lr_max={LR_MAX} with near-zero KL! final_lr={final_lr:.2e}"
    assert lr_at_max_count == 0, \
        f"LR was at lr_max for {lr_at_max_count} out of 50 steps"
    assert ctrl.consecutive_increases == 0, \
        f"consecutive_increases should be 0 (deadband resets it), got {ctrl.consecutive_increases}"
    assert ctrl.n_degenerate == 50, \
        f"n_degenerate={ctrl.n_degenerate}, expected 50 (all below floor)"
    print(f"  PASS: LR stays at {final_lr:.2e} (< lr_max={LR_MAX:.2e}) after 50 near-zero batches")


def test_normal_band_still_works():
    """Genuine low-KL values in [floor, 0.5*target) must still trigger increases."""
    ctrl, opt = _make_controller(verbose=False)
    initial_lr = opt.param_groups[0]["lr"]

    # KL = 0.003 is above kl_floor=1e-4 and below 0.5*0.01=0.005
    low_kl = 0.003
    action = ctrl.step(low_kl)
    assert action == "increased", f"Expected increased for genuine low kl={low_kl}, got {action}"
    assert opt.param_groups[0]["lr"] > initial_lr, \
        f"LR did not increase for genuine low kl={low_kl}"

    # KL in the normal band must be unchanged
    mid_kl = 0.008  # between 0.005 and 0.015
    action = ctrl.step(mid_kl)
    assert action == "unchanged", f"Expected unchanged for mid kl={mid_kl}, got {action}"

    # KL above high threshold must decrease
    high_kl = 0.02
    action = ctrl.step(high_kl)
    assert action == "decreased", f"Expected decreased for high kl={high_kl}, got {action}"

    print("  PASS: normal band logic preserved")


def test_state_dict_roundtrip():
    """Verify state_dict/load_state_dict preserve the new fields."""
    ctrl, _ = _make_controller(verbose=False)

    # Drive some state
    ctrl.step(0.003)   # increased
    ctrl.step(0.0)     # degenerate
    ctrl.step(0.003)   # increased (consecutive=2 now)

    sd = ctrl.state_dict()
    assert "consecutive_increases" in sd
    assert "n_degenerate" in sd
    assert "kl_floor" in sd
    assert "max_consecutive_increases" in sd
    assert sd["consecutive_increases"] == 2
    assert sd["n_degenerate"] == 1

    # Roundtrip
    ctrl2, _ = _make_controller(verbose=False)
    ctrl2.load_state_dict(sd)
    assert ctrl2.consecutive_increases == 2
    assert ctrl2.n_degenerate == 1
    assert ctrl2.kl_floor == KL_FLOOR_DEFAULT
    print("  PASS: state_dict roundtrip")


def test_is_lr_pinned():
    """is_lr_pinned should be True only when a controlled LR is at lr_max."""
    ctrl, opt = _make_controller(verbose=False, lr_max=3.1e-4)
    assert not ctrl.is_lr_pinned, "Should not be pinned at start"

    # Drive LR up by feeding low KL values (capped at max_consecutive_increases)
    for _ in range(10):
        ctrl.step(0.003)
    # After cap + clamping, LR should be at lr_max
    assert ctrl.is_lr_pinned, f"Expected pinned after increases, lr={opt.param_groups[0]['lr']:.2e}"
    print("  PASS: is_lr_pinned")


if __name__ == "__main__":
    print("Running KLAdaptiveLRController safeguard tests...")
    test_zero_nan_negative()
    test_deadband_floor()
    test_consecutive_increase_cap()
    test_lr_never_reaches_max_with_near_zero()
    test_normal_band_still_works()
    test_state_dict_roundtrip()
    test_is_lr_pinned()
    print("\nAll tests PASSED.")

"""run_experiments.py — Sequential ablation study runner.

Runs multiple training experiments back-to-back, each with a different
combination of reward function, intent aggregator, and EV priority module.
Every experiment gets its own ``--save_dir`` so results never overwrite each other.

Usage
-----
    python -m mappo_project.run_experiments --sim_file sumo/OM.sumocfg

All other flags (--n_episodes, --n_workers, etc.) are passed through to
every sub-experiment unchanged.  Per-experiment overrides are defined in
the ``EXPERIMENTS`` list below.

Experiment tuple format
-----------------------
    (save_tag, aggregator, reward, ev_priority)

where each value corresponds to the matching CLI flag:
    aggregator  : "gat" | "mean" | "none"
    reward      : "backpressure" | "waiting_time" | "queue"
    ev_priority : "default" | "none"
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import os
import time

# ═══════════════════════════════════════════════════════════════════════════════
# EXPERIMENT DEFINITIONS — edit this list to add / remove ablation studies.
# Columns: (save_tag, aggregator, reward, ev_priority)
# ═══════════════════════════════════════════════════════════════════════════════
EXPERIMENTS = [
    # Full MAPPO-PIS+GAT (default — identical to plain `python main.py`)
    ("full_mappo",       "gat",  "backpressure", "default"),
    # Ablation: no intent sharing (independent agents)
    ("no_sharing",       "none", "backpressure", "default"),
    # Ablation: mean pooling instead of learned GAT attention
    ("mean_sharing",     "mean", "backpressure", "default"),
    # Ablation: waiting-time reward + GAT
    ("waiting_time_gat", "gat",  "waiting_time", "default"),
    # Ablation: queue-reduction reward + GAT
    ("queue_gat",        "gat",  "queue",        "default"),
    # Ablation: no sharing + no EV priority
    ("no_sharing_no_ev", "none", "backpressure", "none"),
    # Ablation: full GAT but no EV priority
    ("gat_no_ev",        "gat",  "backpressure", "none"),
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multiple MAPPO ablation experiments sequentially.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Required
    parser.add_argument(
        "--sim_file", required=True,
        help="Path to the SUMO .sumocfg simulation config file",
    )
    # Pass-through flags shared by all experiments
    parser.add_argument("--n_episodes",  type=int,  default=300,
                        help="Training episodes per experiment")
    parser.add_argument("--max_steps",   type=int,  default=3600,
                        help="Simulation steps per episode")
    parser.add_argument("--n_workers",   type=int,  default=1,
                        help="Parallel SUMO workers per experiment")
    parser.add_argument("--save_every",  type=int,  default=10,
                        help="Checkpoint / plot interval (episodes)")
    parser.add_argument("--gui",
                        choices=["enable", "disable"], default="disable",
                        help="Enable SUMO GUI")
    parser.add_argument("--base_save_dir", default="./results",
                        help="Root output directory; each experiment gets a sub-folder")
    # Subset selector: run only specific experiments by save_tag
    parser.add_argument("--only", nargs="*", default=None,
                        metavar="TAG",
                        help="If set, run only experiments whose save_tag is listed here")
    return parser.parse_args()


def _run_experiment(
    save_tag: str,
    aggregator: str,
    reward: str,
    ev_priority: str,
    base_args: argparse.Namespace,
) -> int:
    """Launch one training run as a subprocess. Returns the exit code."""
    save_dir = os.path.join(base_args.base_save_dir, save_tag)
    os.makedirs(save_dir, exist_ok=True)

    cmd = [
        sys.executable, "-m", "mappo_project.training_loop",
        "--sim_file",    base_args.sim_file,
        "--n_episodes",  str(base_args.n_episodes),
        "--max_steps",   str(base_args.max_steps),
        "--n_workers",   str(base_args.n_workers),
        "--save_every",  str(base_args.save_every),
        "--gui",         base_args.gui,
        "--save_dir",    save_dir,
        "--reward",      reward,
        "--aggregator",  aggregator,
        "--ev_priority", ev_priority,
    ]

    print(f"\n{'='*70}", flush=True)
    print(f"  EXPERIMENT: {save_tag}", flush=True)
    print(f"    aggregator  = {aggregator}", flush=True)
    print(f"    reward      = {reward}", flush=True)
    print(f"    ev_priority = {ev_priority}", flush=True)
    print(f"    save_dir    = {save_dir}", flush=True)
    print(f"{'='*70}\n", flush=True)

    t0 = time.time()
    result = subprocess.run(cmd)
    elapsed = time.time() - t0

    h = int(elapsed // 3600)
    m = int((elapsed % 3600) // 60)
    s = int(elapsed % 60)
    duration_str = f"{h}h {m:02d}m {s:02d}s" if h > 0 else f"{m}m {s:02d}s"

    status = "OK" if result.returncode == 0 else f"FAILED (rc={result.returncode})"
    print(f"\n  [{save_tag}] finished in {duration_str} — {status}\n", flush=True)
    return result.returncode


def main() -> None:
    args = _parse_args()

    experiments = EXPERIMENTS
    if args.only:
        only_set = set(args.only)
        experiments = [e for e in EXPERIMENTS if e[0] in only_set]
        if not experiments:
            print(f"[run_experiments] No experiments match --only {args.only}. "
                  f"Available tags: {[e[0] for e in EXPERIMENTS]}", flush=True)
            sys.exit(1)

    print(f"\n{'='*70}", flush=True)
    print(f"  run_experiments.py — {len(experiments)} experiment(s) queued", flush=True)
    print(f"  base_save_dir : {args.base_save_dir}", flush=True)
    print(f"  sim_file      : {args.sim_file}", flush=True)
    print(f"  n_episodes    : {args.n_episodes}", flush=True)
    print(f"{'='*70}", flush=True)

    results: list[tuple[str, int]] = []
    wall_t0 = time.time()

    for save_tag, aggregator, reward, ev_priority in experiments:
        rc = _run_experiment(save_tag, aggregator, reward, ev_priority, args)
        results.append((save_tag, rc))

    # ── Summary ──────────────────────────────────────────────────────────────
    total_elapsed = time.time() - wall_t0
    h = int(total_elapsed // 3600)
    m = int((total_elapsed % 3600) // 60)
    s = int(total_elapsed % 60)
    total_str = f"{h}h {m:02d}m {s:02d}s" if h > 0 else f"{m}m {s:02d}s"

    print(f"\n{'='*70}", flush=True)
    print(f"  All experiments complete — total wall time: {total_str}", flush=True)
    print(f"{'='*70}", flush=True)
    n_ok   = sum(1 for _, rc in results if rc == 0)
    n_fail = len(results) - n_ok
    for tag, rc in results:
        status = "✓ OK" if rc == 0 else f"✗ FAILED (rc={rc})"
        print(f"    {tag:<30} {status}", flush=True)
    print(f"\n  {n_ok}/{len(results)} succeeded"
          + (f"  ({n_fail} FAILED)" if n_fail else "") + "\n", flush=True)

    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()

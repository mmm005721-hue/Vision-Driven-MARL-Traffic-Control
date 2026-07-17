<p align="center">
  <img src="https://img.shields.io/badge/status-active--development-2ea043?style=for-the-badge" alt="Status">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/license-MIT-green?style=for-the-badge" alt="License">
  <img src="https://img.shields.io/badge/SUMO-%E2%89%A51.18-E5760C?style=for-the-badge&logo=eclipsesumo&logoColor=white" alt="SUMO">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
</p>

<h1 align="center">SmartTraffic-OM</h1>

<p align="center">
  <b>Multi-Agent Reinforcement Learning for Adaptive Traffic Signal Control</b><br>
  <i>Graduation Project — Faculty of Computers and Artificial Intelligence, Sphinx University (Assiut, Egypt)</i>
</p>

<p align="center">
  <a href="https://github.com/mmm005721-hue/Vision-Driven-MARL-Traffic-Control#readme">Documentation</a> •
  <a href="https://github.com/mmm005721-hue/Vision-Driven-MARL-Traffic-Control#installation">Installation</a> •
  <a href="https://github.com/mmm005721-hue/Vision-Driven-MARL-Traffic-Control#usage">Usage</a> •
  <a href="https://github.com/mmm005721-hue/Vision-Driven-MARL-Traffic-Control#citation">Citation</a>
</p>

---

## Overview

SmartTraffic-OM is a multi-agent reinforcement learning system that optimizes traffic signal control at urban intersections. It combines **MAPPO** (Multi-Agent Proximal Policy Optimization) with a **hierarchical graph-attention (GAT)** intent-sharing mechanism, enabling traffic signals to coordinate across a network without a fully centralised controller.

Each traffic signal learns a local policy while exchanging compressed "intent" messages with neighbours through local clusters and an inter-cluster gateway, enabling scalable coordination across large intersection networks.

**Key features:**

- **MAPPO + Hierarchical GAT** — Multi-agent PPO with local-cluster + gateway attention for scalable coordination.
- **KL-adaptive learning rates** — Per-group (actor / critic / GAT) learning rates that scale automatically based on observed policy KL divergence.
- **Emergency vehicle priority** — Dedicated reward shaping and phase-selection bias for emergency vehicles.
- **SUMO simulation** — Evaluated on a real intersection network modelled from Assiut, Egypt, using the Eclipse SUMO traffic simulator.

---

## Baselines

| Algorithm | Intent Sharing | Description |
|---|---|---|
| **MAPPO + Hierarchical GAT** | Hierarchical GAT | **Proposed method** |
| MAPPO + Flat GAT | Flat (full) GAT | No local clustering |
| MAPPO + Mean intent | Mean pooling | Simple neighbour averaging |
| MAPPO + No sharing | None | Independent learners |
| IPPO | None | Independent PPO baseline |
| Fixed-Time | — | Pre-timed signal plans |
| Webster + Pressure | — | Actuated with Webster splits |

---

## Repository Structure

```
Vision-Driven-MARL-Traffic-Control/
├── main.py                       # Entry point
├── pyproject.toml                # Project metadata & build config
├── requirements.txt              # Python dependencies
├── LICENSE                       # MIT License
├── MANIFEST.in                   # Source distribution manifest
│
├── sumo/                         # SUMO simulation network files
│   ├── OM.sumocfg                # SUMO simulation config
│   ├── OM.net.xml                # Road network
│   ├── OM.rou.xml                # Vehicle routes
│   ├── OM.add.xml                # Detectors and additional logic
│   ├── OM_detectors.add.xml      # Lane-area detector definitions
│   ├── OM.png                    # Network topology image
│   └── e2_*.xml                  # Lane-area detector XML files
│
├── mappo_project/                # Core Python package
│   ├── agent.py                  # MAPPOAgent, RolloutBuffer
│   ├── config.py                 # Hyperparameters, network maps
│   ├── networks.py               # Neural network architectures (Actor, Critic, GAT)
│   ├── intent_aggregators.py     # GAT / flat GAT / mean intent aggregators
│   ├── training_loop.py          # Main MAPPO+GAT training loop
│   ├── training_loop_ippo.py     # IPPO training loop
│   ├── training_loop_vanilla_ppo.py  # Vanilla PPO training loop
│   ├── ippo.py                   # Independent PPO implementation
│   ├── vanilla_ppo.py            # Vanilla PPO implementation
│   ├── rewards.py                # Reward functions (backpressure, etc.)
│   ├── kl_adaptive_lr.py         # KL-adaptive learning rate controller
│   ├── ev_priority.py            # Emergency vehicle priority logic
│   ├── sumo_env.py               # SUMO environment wrapper
│   ├── eval_framework.py         # Evaluation framework
│   ├── evaluate.py               # Evaluation script
│   ├── run_experiments.py        # Full ablation experiment runner
│   ├── metrics_and_eval.py       # Metrics and evaluation utilities
│   ├── visualization.py          # Plotting / visualization
│   ├── xml_metrics.py            # XML metrics parser
│   └── verify_xml_metrics.py     # Cross-check TraCI vs SUMO XML metrics
│
├── test_gat_gradient_flow.py     # GAT gradient flow sanity check
├── test_kl_controller_degenerate.py  # KL controller degenerate-input tests
├── evall.py                      # Evaluation utility script
└── IPPO.txt                      # IPPO vs MAPPO evaluation results
```

---

## Requirements

- **SUMO** (>= 1.18) — [Installation guide](https://sumo.dlr.de/docs/Installing/index.html)
- **Python** 3.10+
- **PyTorch** (with CUDA recommended for GPU training)
- **PyG** (torch-geometric) for GAT layers

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/mmm005721-hue/Vision-Driven-MARL-Traffic-Control.git
cd Vision-Driven-MARL-Traffic-Control

# 2. Install the package in editable mode
pip install -e .

# 3. (Optional) Install with ONNX export support
pip install -e ".[onnx]"

# 4. (Optional) Install development tools
pip install -e ".[dev]"

# 5. Ensure SUMO is installed and on your PATH
sumo --version   # should print SUMO version >= 1.18
```

---

## Usage

### Train MAPPO + Hierarchical GAT (default)

```bash
python main.py --sim_file sumo\OM.sumocfg --n_episodes 300
```

### Train baselines

```bash
# Flat GAT (no hierarchical clustering)
python main.py --sim_file sumo\OM.sumocfg --algorithm flat_gat

# Independent PPO
python main.py --sim_file sumo\OM.sumocfg --algorithm ippo

# IPPO with local critic
python main.py --sim_file sumo\OM.sumocfg --algorithm ippo --ippo_critic local
```

### Resume training

```bash
python main.py --sim_file sumo\OM.sumocfg --resume_from latest --save_dir ./results
```

### Evaluate a checkpoint

```bash
python -m mappo_project.evaluate --sim_file sumo\OM.sumocfg --save_dir ./results --checkpoint latest
```

### Run full ablation matrix

```bash
python -m mappo_project.run_experiments --sim_file sumo\OM.sumocfg
```

### Validate XML metrics

```bash
python -m mappo_project.verify_xml_metrics --sim_file sumo\OM.sumocfg
```

Cross-checks TraCI-reported emissions against SUMO's own XML output.

---

## Key CLI Flags

| Flag | Description |
|---|---|
| `--sim_file` | Path to SUMO `.sumocfg` file |
| `--algorithm` | `mappo_gat` (default), `flat_gat`, `ippo` |
| `--aggregator` | `gat`, `flat_gat`, `mean`, `none` |
| `--reward` | `backpressure` (default), `waiting_time`, `queue`, `max_pressure` |
| `--adaptive_lr` / `--no-adaptive_lr` | Toggle KL-adaptive LR (default: on) |
| `--ev_priority` | `default` or `none` |
| `--seed_enable` | Deterministic per-episode seeding |
| `--n_episodes` | Number of training episodes |
| `--save_dir` | Directory for checkpoints and outputs |

Pass `--help` on any entrypoint for the full list.

---

## Training Outputs

Training creates the following under `--save_dir`:

```
results/
├── <config_name>/
│   ├── checkpoints/          # Model checkpoints (.pt, .onnx)
│   ├── plots/                # Training & comparison plots
│   ├── tensorboard/          # TensorBoard event logs
│   ├── episode_*.csv         # Per-episode metrics
│   └── RL_vs_FixedTime_comparison*.xlsx
```

These files are regenerable and **excluded from version control** via `.gitignore`.

---

## Project Architecture

```
                    ┌─────────────────────┐
                    │   SUMO Simulator     │
                    │   (OM.sumocfg)       │
                    └─────────┬───────────┘
                              │ TraCI
                    ┌─────────▼───────────┐
                    │    sumo_env.py       │
                    │  (Environment Wrap)  │
                    └─────────┬───────────┘
                              │
              ┌───────────────┼───────────────┐
              │               │               │
    ┌─────────▼──────┐ ┌─────▼──────┐ ┌──────▼────────┐
    │   MAPPO Agent   │ │   IPPO     │ │  Vanilla PPO  │
    │   (agent.py)    │ │ (ippo.py)  │ │ (vanilla_ppo) │
    └─────────┬──────┘ └────────────┘ └───────────────┘
              │
    ┌─────────▼──────────────────┐
    │  Hierarchical GAT          │
    │  (intent_aggregators.py)   │
    │  ┌───────┐   ┌─────────┐  │
    │  │ Local │──▶│ Gateway │  │
    │  │ Clusters│  │ Attention│  │
    │  └───────┘   └─────────┘  │
    └────────────────────────────┘
```

---

## Citation

If you use this work in your research, please cite:

```bibtex
@misc{smarttraffic-om,
  title     = {{SmartTraffic-OM}: Multi-Agent RL for Adaptive Traffic Signal Control},
  author    = {{Sphinx University --- Faculty of Computers and Artificial Intelligence}},
  year      = {2025},
  url       = {https://github.com/mmm005721-hue/Vision-Driven-MARL-Traffic-Control},
  license   = {MIT}
}
```

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  Developed at <b>Sphinx University</b> — Faculty of Computers and Artificial Intelligence<br>
  Assiut, Egypt
</p>

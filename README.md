<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://img.shields.io/badge/status-active--development-2ea043?style=flat-square">
  <img alt="Status" src="https://img.shields.io/badge/status-active--development-1f883d?style=flat-square">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square">
</picture>
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://img.shields.io/badge/license-MIT-green?style=flat-square">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green?style=flat-square">
</picture>

# SmartTraffic-OM

Multi-agent reinforcement learning system for adaptive traffic signal control,
developed as a graduation project at the **Faculty of Computers and Artificial
Intelligence, Sphinx University** (Assiut, Egypt).

---

## Overview

The system combines MAPPO with a **hierarchical graph-attention (GAT)**
intent-sharing mechanism: each traffic signal learns a local policy while
exchanging compressed "intent" messages with neighbours through local clusters
and an inter-cluster gateway. This lets signals coordinate across the network
without a fully centralised controller.

**Key features:**

- **MAPPO + Hierarchical GAT** — multi-agent PPO with local-cluster + gateway
  attention for scalable coordination.
- **KL-adaptive learning rates** — per-group (actor / critic / GAT) LRs that
  scale automatically based on observed policy KL divergence.
- **Emergency vehicle priority** — dedicated reward shaping and phase-selection
  bias for emergency vehicles.
- **SUMO simulation** — evaluated on a real intersection network modelled from
  Assiut, Egypt, using the Eclipse SUMO traffic simulator.

**Baselines included:**

| Algorithm | Intent sharing | Description |
|---|---|---|
| MAPPO + Hierarchical GAT | Hierarchical GAT | Proposed method |
| MAPPO + Flat GAT | Flat (full) GAT | No local clustering |
| MAPPO + Mean intent | Mean pooling | Simple neighbour averaging |
| MAPPO + No sharing | None | Independent learners |
| IPPO | None | Independent PPO baseline |
| Fixed-Time | — | Pre-timed signal plans |
| Webster + Pressure | — | Actuated with Webster splits |

---

## Repository structure

```
SmartTraffic-OM/
├── main.py                  # Entry point
├── sumo/                    # SUMO simulation files
│   ├── OM.sumocfg           # SUMO simulation config
│   ├── OM.net.xml           # Road network
│   ├── OM.rou.xml           # Vehicle routes
│   ├── OM.add.xml           # Detectors and additional logic
│   ├── OM.png               # Network topology image
│   └── e2_*.xml             # Lane-area detectors
├── mappo_project/            # Python package
│   ├── agent.py             # MAPPOAgent, RolloutBuffer
│   ├── config.py            # Hyperparameters, network maps
│   ├── training_loop.py     # Main training loop (MAPPO+GAT)
│   ├── training_loop_ippo.py
│   ├── ippo.py
│   ├── networks.py
│   ├── intent_aggregators.py
│   ├── kl_adaptive_lr.py
│   ├── rewards.py
│   ├── ev_priority.py
│   ├── sumo_env.py
│   ├── metrics_and_eval.py
│   ├── eval_framework.py
│   ├── evaluate.py
│   ├── run_experiments.py
│   ├── visualization.py
│   ├── xml_metrics.py
│   └── verify_xml_metrics.py
├── pyproject.toml
├── LICENSE
├── requirements.txt
└── .gitignore
```

---

## Requirements

- **SUMO** (≥1.18) — [Installation guide](https://sumo.dlr.de/docs/Installing/index.html)
- Python 3.10+

## Installation

```bash
# 1. Install SUMO (see link above)

# 2. Clone and install the package
git clone https://github.com/your-org/SmartTraffic-OM.git
cd SmartTraffic-OM
pip install -e .

# 3. (Optional) ONNX support
pip install -e ".[onnx]"

# 4. (Optional) Development tools
pip install -e ".[dev]"
```

---

## Usage

### Train MAPPO + Hierarchical GAT (default)

```bash
python main.py --sim_file sumo\OM.sumocfg --n_episodes 300
```

### Train baselines

```bash
python main.py --sim_file sumo\OM.sumocfg --algorithm flat_gat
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

### Key CLI flags

| Flag | Description |
|---|---|
| `--algorithm` | `mappo_gat` (default), `flat_gat`, `ippo` |
| `--aggregator` | `gat`, `flat_gat`, `mean`, `none` |
| `--reward` | `backpressure` (default), `waiting_time`, `queue`, `max_pressure` |
| `--adaptive_lr` / `--no-adaptive_lr` | Toggle KL-adaptive LR (default: on) |
| `--ev_priority` | `default` or `none` |
| `--seed_enable` | Deterministic per-episode seeding |

Pass `--help` on any entrypoint for the full list.

---

## Outputs

Training creates the following under `--save_dir`:

```
results/
├── checkpoints/
├── plots/
├── logs/
├── tensorboard/
└── evaluation_report.html
```

These files are regenerable and **not tracked** in the repository.

---

## Validating metrics

```bash
python -m mappo_project.verify_xml_metrics --sim_file sumo\OM.sumocfg
```

Cross-checks TraCI-reported emissions against SUMO's own XML output.

---

## Citation

```bibtex
@misc{smarttraffic-om,
  title = {{SmartTraffic-OM}: Multi-Agent RL for Adaptive Traffic Signal Control},
  author = {{Sphinx University — FCIS}},
  year = {2025},
  howpublished = {\url{https://github.com/your-org/SmartTraffic-OM}}
}
```

---

## License

Distributed under the MIT License. See `LICENSE` for more information.

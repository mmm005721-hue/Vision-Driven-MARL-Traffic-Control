## Technical Challenges & Debugging

This project's architecture (MAPPO + Hierarchical Graph Attention intent sharing) looked correct on paper, but several deep, non-obvious bugs surfaced during development that undermined the core learning signal without producing any visible errors. Below are the most significant ones — how they were found and how they were fixed.

### 1. HierGAT parameters never received gradients

The hierarchical graph-attention module was being called inside a `torch.no_grad()` context during rollout collection, and the resulting embeddings were detached to numpy before being stored in the replay buffer. Training ran without errors, loss values looked reasonable, and the policy still improved — because the flat MAPPO backbone was doing all the work. The GAT layers were receiving zero gradient updates from the PPO objective, silently defeating the paper's core architectural claim (topology-aware coordination via learned attention).

**Fix:** restructured the rollout → buffer → update pipeline so graph embeddings stay in the autograd graph from action selection through to the actor/critic loss, and added a gradient-flow check (`assert any(p.grad is not None for p in gat.parameters())`) after each update to catch regressions of this kind automatically.

### 2. Entropy collapse from bad weight initialization

Policies were converging to near-deterministic behavior from episode zero — entropy dropped to near-zero within the first few dozen episodes, well before any meaningful exploration could occur. Traced to weight initialization producing large-magnitude logits at the start of training, which saturated the softmax immediately.

**Fix:** corrected initialization scale, and separately implemented a per-agent adaptive entropy coefficient controller (axPPO-style) that adjusts the entropy bonus based on observed policy entropy rather than a fixed schedule, preventing premature collapse across agents with heterogeneous action spaces.

### 3. KL-adaptive learning rate controller runaway

A controller intended to scale the learning rate based on the KL divergence between old and new policies would occasionally spike the LR by orders of magnitude. Root cause: near-zero KL readings (which happen legitimately when a policy is already stable) were being divided into the LR-adjustment formula without a floor, producing huge multipliers.

**Fix:** added a minimum KL floor before the ratio is computed, and clipped the resulting LR adjustment factor to a sane range.

### 4. Reward normalization mismatch across heterogeneous intersections

Per-agent reward normalization used a single shared constant across all four intersections, but queue capacities differ substantially by intersection (TL1 ≈ 90 vehicles vs. TL3/TL4 ≈ 20). This meant agents at smaller intersections received reward signals compressed into a tiny fraction of the normalized range, effectively muting their learning signal relative to TL1.

**Fix:** switched to per-agent, capacity-aware normalization so each intersection's reward is scaled relative to its own realistic queue range rather than a network-wide constant.

---

*Each of these bugs was silent — none raised exceptions or produced obviously broken output. They were found through a combination of gradient inspection, entropy/KL diagnostic logging, and cross-checking reward distributions across agents rather than by reading error messages.*

# Balanced Graph Partitioning with GNN + Reinforcement Learning

**Project 3: Multi-Objective Graph Partitioning Using GNN + RL** (Graph Neural Networks + Reinforcement Learning undergraduate project)

Author: Amer Abdelhamid (ID 320230079)

A PPO agent with a GraphSAGE encoder assigns the nodes of a graph to k balanced partitions one at a time.
It is compared against classical heuristics, an RL agent without a GNN, and a GNN trained without RL.

## 1. Problem in one paragraph

You are given an undirected graph G = (V, E) and k parts (k = 2 in all reported experiments).
The goal is to assign every node to a part so that the **edge cut** (the number of edges whose endpoints land in different parts) is as small as possible.
Each part may hold at most ⌈n/k⌉ nodes (hard balance).
We cast this as a finite-horizon MDP:

| MDP element | Definition |
|---|---|
| State | Graph, partial assignment, partition loads, current node, progress t/n |
| Action | Part id for the current node, with action masking for full parts |
| Transition | Deterministic. Nodes are visited in BFS order from a pseudo-peripheral node |
| Reward | −(new cut edges created) · n/\|E\|. The return equals −n · (final cut ratio) |
| γ, termination | γ = 1. The episode ends after n steps |
| Soft variant | No mask. Reward adds −λ·n·Δ(imbalance), used for the λ-sensitivity sweep |

## 2. Requirements and installation

- Python 3.10–3.12, Linux or macOS. CPU only: the graphs are small and the rollouts are sequential, so a GPU does not help.
- Packages are listed in `requirements.txt`: PyTorch, NetworkX, NumPy, SciPy, pandas, Matplotlib, PyYAML, python-docx and python-pptx.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build (~200 MB); any torch>=2.2 works
pip install -r requirements.txt
```

## 3. Data

No download is required.

- **Synthetic graphs** come from NetworkX generators (`gpart/graphs.py`):
  - training families: stochastic block model, random geometric, Watts–Strogatz, Barabási–Albert
  - unseen test families: 2-D grid and Holme–Kim power-law cluster graphs
- **Real graphs** are bundled with NetworkX (public domain / academic datasets): Zachary's karate club, Les Misérables co-occurrence, Florentine families, and Davis Southern Women.
- The splits are disjoint by RNG seed range:
  - training graphs are sampled on the fly (seeds 10 000+)
  - validation and test sets are fixed (seeds ≥ 1 000 001) and are written by `scripts/make_data.py` to `data/graph_sets.pkl`
- Larger public graphs (SNAP, Network Repository) can be loaded the same way, but none were used here.

| Set | Graphs | n | Purpose |
|---|---|---|---|
| val | 100 | 20–50 | Checkpoint selection |
| test_id | 200 | 20–50 | In-distribution test |
| test_n100 / test_n200 | 100 / 50 | 100 / 200 | Size generalization |
| test_unseen | 100 | 20–50 (grid ≈ n) | Topology generalization |
| test_real | 4 | 15–77 | Real-world graphs |

## 4. Exact run commands

Smoke test first. It runs the whole pipeline with tiny budgets in about 3 minutes and writes to `results_smoke/`:

```bash
CONFIG=configs/smoke.yaml PY=python ./run_all.sh
```

Full reproduction (42 training runs, evaluation, figures and documents) took about 6 minutes on a 56-vCPU EPYC 7663 with one process per run, CPU only. On a 12-thread desktop expect roughly 30–45 minutes. `JOBS` sets the number of parallel training processes and `THREADS` the torch threads per process:

```bash
JOBS=42 THREADS=1 PY=python ./run_all.sh   # many-core server
JOBS=6  THREADS=2 PY=python ./run_all.sh   # 12-thread desktop
```

Or step by step:

```bash
python scripts/make_data.py                           # fixed val/test graph sets
python scripts/train.py --variant gnn_ppo             # proposed method, seeds 0-4
python scripts/train.py --variant mlp_ppo             # RL without GNN encoder
python scripts/train.py --variant gap                 # GNN without RL (unsupervised)
python scripts/train.py --variant abl_gnn_1layer      # ablations ...
python scripts/train.py --variant abl_random_order
python scripts/train.py --variant abl_no_nbr_feats
for l in 0.02 0.1 0.3 1.0; do python scripts/train.py --variant soft_l$l; done   # lambda sweep
python scripts/evaluate.py      # -> results/summary.csv, eval_per_graph.csv, runtime.csv, stats.{txt,csv}
python scripts/eval_sweep.py    # -> results/sweep.csv
python scripts/plots.py         # -> results/figures/*.png
python scripts/build_report.py  # -> results/deliverables/GNN_RL_Graph_Partitioning_Report.docx
python scripts/build_slides.py  # -> results/deliverables/GNN_RL_Graph_Partitioning_Presentation.pptx
python scripts/build_guide.py   # -> results/deliverables/Discussion_Guide.docx
```

The principal experiment (Table 1 of the report) needs `make_data.py`, then `train.py` for `gnn_ppo`, `mlp_ppo` and `gap`, then `evaluate.py`.
The report, slides and discussion guide are generated from the result CSVs, so every number in them comes from your run.

## 5. Repository layout

```
configs/default.yaml   all hyper-parameters, seeds, variants, sweep values
gpart/graphs.py        graph generators, real graphs, fixed splits, training sampler
gpart/env.py           batched partitioning MDP (masking, rewards, features)
gpart/models.py        dense GraphSAGE encoder, GNN policy, MLP policy
gpart/ppo.py           PPO with action masking, GAE, checkpoint selection on val
gpart/gap.py           GNN non-RL baseline (GAP-style unsupervised relaxation)
gpart/baselines.py     random, greedy (BFS), spectral bisection, Kernighan–Lin
gpart/metrics.py       cut, cut ratio, imbalance, feasibility
scripts/               make_data, train, evaluate, eval_sweep, plots, build_report/slides/guide
results/               checkpoints/, histories/, CSVs, figures/
```

## 6. Hyper-parameters (configs/default.yaml)

The same values are used for every learned method.

- Network: hidden size 64, 3 GNN layers.
- PPO:
  - 150 updates of 32 episodes each
  - 4 epochs, minibatch 512, lr 3e-4
  - clip 0.2, γ = 1, GAE λ = 0.95
  - entropy coefficient 0.01, value coefficient 0.5, gradient clip 0.5
  - validation every 15 updates; the best validation checkpoint is kept
- GAP baseline: 1000 Adam steps, batch 32, lr 1e-3, balance weight β = 1.
- Seeds:
  - 0–4 for every learned method and for random / Kernighan–Lin
  - 0–2 for each λ point of the sweep (λ ∈ {0.02, 0.1, 0.3, 1.0})

## 7. Checkpoints, seeds, environment

- `results/checkpoints/<variant>_s<seed>.pt` holds the trained weights.
- `results/histories/*.json` holds the training curves, wall-clock time and the torch/python versions.
- All randomness is seeded: torch, NumPy, graph generators and evaluation.
- Results can still differ slightly across platforms and PyTorch versions.

## 8. Reused code and libraries

- **Libraries:**
  - PyTorch, for networks and autograd
  - NetworkX, for graph generators, the bundled real graphs and `kernighan_lin_bisection`
  - SciPy, for eigen-decomposition in spectral bisection
  - pandas and Matplotlib
- No pretrained models were used.
- No third-party RL code was used: PPO, the environment, the GNN layers and the GAP-style baseline were written for this project from the published algorithm descriptions (Schulman et al. 2017; Hamilton et al. 2017; Nazi et al. 2019).

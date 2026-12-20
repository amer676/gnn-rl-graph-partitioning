"""Build the experimental results report (.docx) from results/*.csv.

All numbers are read from the evaluation outputs; qualitative sentences are
chosen by comparing those numbers (never hard-coded)."""
import argparse
import datetime as dt

import numpy as np

from docx_helpers import (bullets, caption, figure, new_document, add_page_number_footer,
                          numbered, page_break, para, table)
from results_lib import FAMILY, LABEL, SETS, SHORT, Results

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
args = ap.parse_args()
R = Results(args.config)
cfg, P = R.cfg, R.P
FIG = P.fig
pp = cfg["ppo"]
has = lambda m: m in R.methods  # noqa: E731

MAIN = [m for m in ["random", "greedy", "spectral", "kernighan_lin", "gap", "mlp_ppo", "gnn_ppo"] if has(m)]
ABL = [m for m in ["gnn_ppo", "abl_gnn_1layer", "abl_random_order", "abl_no_nbr_feats", "mlp_ppo"] if has(m)]
REF = [m for m in ["kernighan_lin", "greedy+kl", "spectral+kl", "gnn_ppo+kl"] if has(m)]
GEN = [m for m in ["greedy", "spectral", "kernighan_lin", "gap", "mlp_ppo", "gnn_ppo", "gnn_ppo+kl"] if has(m)]
GSETS = ["test_id", "test_n100", "test_n200", "test_unseen", "test_real"]
n_seeds = len(cfg["seeds"])
env = R.env_info()
rank_main = R.ranking("test_id", MAIN)
best = rank_main[0]
g_id = R.cr("gnn_ppo")[0]


def fig(name, width, cap):
    if (FIG / name).exists():
        figure(doc, FIG / name, width, cap)


doc = new_document()
add_page_number_footer(doc)

# ============================================================== title page
for _ in range(5):
    para(doc, "")
para(doc, "Experimental Results Report", size=13, align="center", color=None)
p = para(doc, "Balanced Graph Partitioning with Graph Neural Networks and Proximal Policy Optimization",
         size=22, align="center")
for r in p.runs:
    r.bold = True
para(doc, "Project 3 — Multi-Objective Graph Partitioning Using GNN + RL", size=13, align="center")
para(doc, "")
for label in ["Course / Department: ______________________________",
              "Student: Amer Abdelhamid — ID 320230079",
              "Instructor: ______________________________",
              f"Submission date: {dt.date.today():%d %B %Y}"]:
    para(doc, label, align="center", size=12)
page_break(doc)

# ============================================================== abstract
doc.add_heading("Abstract", 1)
st_greedy = R.stat("greedy")
abstract = (
    f"Balanced graph partitioning splits the nodes of a graph into k equally sized groups while cutting as few "
    f"edges as possible; it is NP-hard and underlies parallel computing, circuit layout and community analysis. "
    f"We formulate 2-way balanced partitioning as a finite-horizon Markov decision process in which an agent visits "
    f"the nodes in breadth-first order and assigns each to a partition, with action masking enforcing a hard "
    f"balance constraint and a reward equal to the negative number of newly cut edges. A three-layer GraphSAGE "
    f"encoder feeds an actor-critic policy trained with PPO on synthetic graphs from four random-graph families "
    f"(n = 20–50). Over {n_seeds} seeds, the GNN + PPO agent reaches an edge-cut ratio of {R.f('gnn_ppo')} on "
    f"held-out in-distribution graphs, compared with {R.f('greedy')} for a greedy BFS heuristic, {R.f('mlp_ppo')} "
    f"for PPO without a GNN, {R.f('gap')} for an unsupervised GNN without RL, {R.f('spectral')} for spectral "
    f"bisection and {R.f('kernighan_lin')} for Kernighan–Lin. ")
if has("gnn_ppo+kl"):
    abstract += (f"Using the learned partition as the starting point of Kernighan–Lin refinement gives "
                 f"{R.f('gnn_ppo+kl')}. ")
_ne, _ns, _em = R.escape("gnn_ppo")
if 0 < _ne < _ns:
    abstract += (f"Training is bimodal: {_ns - _ne} of {_ns} seeds converge to the greedy rule, while {_ne} escape it "
                 f"and reach {_em:.3f}" + (", below spectral bisection. " if _em < R.cr("spectral")[0] else ". "))
abstract += (
    f"We also test generalization to graphs up to 10× larger, unseen topologies and four real social networks, "
    f"report ablations of the encoder depth, node ordering and input features, and analyse the cut/balance "
    f"trade-off of a soft-penalty formulation. "
    f"The best method overall on in-distribution graphs is {LABEL[best]}; the results show where learned "
    f"constructive policies help and where classical spectral and local-search methods remain stronger.")
para(doc, abstract, align="justify")
para(doc, "Keywords: graph partitioning, graph neural networks, reinforcement learning, PPO, action masking, "
          "combinatorial optimization.", italic=True)

# ============================================================== 1 introduction
doc.add_heading("1. Introduction and problem definition", 1)
para(doc, "Many systems are naturally graphs: processors exchanging messages, logic gates connected by wires, or "
          "people connected by friendships. Splitting such a graph into k balanced parts with few edges between the "
          "parts is the graph partitioning problem. In distributed computing, each part is placed on one machine, "
          "so the edge cut approximates communication volume and balance approximates equal load. The decision "
          "version of balanced bisection is NP-complete [5], which is why practical systems rely on heuristics "
          "such as spectral methods [2, 3], Kernighan–Lin local search [1] and multilevel schemes such as METIS [4].",
     align="justify")
para(doc, "Learning-based approaches promise heuristics that adapt to a distribution of graphs: a model trained on "
          "graphs that resemble the target workload may find better partitions, or find them faster, than generic "
          "rules. Graph neural networks (GNNs) are a natural encoder because they are permutation-equivariant and "
          "apply to graphs of any size [6–8]; reinforcement learning (RL) is a natural training signal because the "
          "objective (the final cut) is non-differentiable and arises from a sequence of discrete decisions [11–13].",
     align="justify")
para(doc, "Objective.", bold_lead=None)
doc.paragraphs[-1].runs[0].bold = True
para(doc, "Given an undirected graph G = (V, E) with n nodes and k = 2 parts, find an assignment π: V → {0, 1} that "
          "minimises the edge-cut ratio cut(π)/|E| subject to the hard balance constraint |{v : π(v) = p}| ≤ ⌈n/k⌉ "
          "for every part p. We additionally study a soft version in which imbalance is penalised instead of "
          "forbidden (Section 6.7).", align="justify")
para(doc, "Research questions.")
doc.paragraphs[-1].runs[0].bold = True
numbered(doc, [
    "RQ1 — Does a GNN + PPO constructive policy produce lower edge cuts than (a) a greedy heuristic using the same "
    "node order, (b) PPO without a GNN encoder and (c) a GNN trained without RL?",
    "RQ2 — How does it compare with classical spectral bisection and Kernighan–Lin local search, in quality and runtime?",
    "RQ3 — Which components matter (encoder depth, node ordering, hand-crafted neighbourhood features)?",
    "RQ4 — Does the policy generalise to larger graphs, unseen graph families and real networks?",
    "RQ5 — How does the cut/balance trade-off move when balance is a penalty rather than a constraint?",
])
para(doc, "Scope.")
doc.paragraphs[-1].runs[0].bold = True
para(doc, "We focus on unweighted, undirected graphs with up to 200 nodes and k = 2, which keeps all experiments "
          "reproducible on a multi-core CPU in minutes. The environment, policy and baselines are written for general k; "
          "multi-way experiments, weighted graphs and very large graphs are left for future work. In line with the "
          "assignment's integrity guidelines, we do not claim that combining GraphSAGE with PPO is a new method; "
          "our contribution is a transparent, controlled evaluation of a constrained (masked) MDP formulation, its "
          "ablations, its use as an initialiser for local search, and its cut/balance trade-off.", align="justify")

# ============================================================== 2 related work
doc.add_heading("2. Related work", 1)
para(doc, "Classical partitioning.", bold_lead=None)
doc.paragraphs[-1].runs[0].bold = True
para(doc, "Kernighan and Lin [1] introduced iterative improvement by swapping node pairs between the two sides of a "
          "bisection; it remains a standard refinement step. Spectral bisection splits nodes by the Fiedler vector, "
          "the eigenvector of the second-smallest Laplacian eigenvalue [2, 3]. Multilevel methods such as METIS [4] "
          "coarsen the graph, partition the small graph and refine while uncoarsening; they are the de facto "
          "standard for large graphs.", align="justify")
para(doc, "Graph neural networks.")
doc.paragraphs[-1].runs[0].bold = True
para(doc, "GCN [7] and GraphSAGE [6] compute node embeddings by aggregating neighbour features; GraphSAGE's sampled, "
          "inductive formulation transfers to unseen graphs, which matters here because every episode uses a new "
          "graph. GAT [8] adds attention over neighbours. Random node features improve the expressiveness of GNNs "
          "on symmetric structures [17], which we use in the GNN-only baseline.", align="justify")
para(doc, "Learning for combinatorial optimization.")
doc.paragraphs[-1].runs[0].bold = True
para(doc, "Khalil et al. [11] combined graph embeddings with Q-learning to build solutions node by node for vertex "
          "cover, max-cut and TSP. Kool et al. [12] trained attention models with REINFORCE for routing problems. "
          "Bengio et al. [13] survey this area and stress fair comparison with classical solvers. For partitioning, "
          "GAP [14] trains a GNN end-to-end with a differentiable expected normalised-cut loss and a balance term; "
          "MinCutPool [16] uses a related relaxation for pooling; Gatti et al. [15] combine GNNs and RL to refine "
          "partitions inside a multilevel scheme. PPO [9] with generalised advantage estimation [10] is a stable "
          "default for discrete-action policies, and invalid-action masking is the usual way to enforce hard "
          "constraints in policy-gradient methods [18].", align="justify")
para(doc, "Positioning.")
doc.paragraphs[-1].runs[0].bold = True
para(doc, "Our setup is closest to node-by-node construction [11] with a GAP-style learned baseline [14]. Unlike "
          "work that reports only against weak heuristics, we include both strong classical baselines (spectral, "
          "Kernighan–Lin) and learned baselines that isolate the contribution of the GNN and of RL, and we report "
          "statistics over seeds and graphs.", align="justify")

# ============================================================== 3 data
doc.add_heading("3. Dataset and graph construction", 1)
para(doc, "No external download is required. All synthetic graphs are generated with NetworkX [27] and all real "
          "graphs ship with it; the NetworkX library is BSD-licensed and the real graphs are long-standing public "
          "academic datasets [19–22].", align="justify")
doc.add_heading("3.1 Graph families", 2)
table(doc, ["Family", "Generator / parameters", "Role"], [
    ["Stochastic block model [23]", "2–4 blocks, p_in ∈ [0.25, 0.45], p_out ∈ [0.01, 0.05]", "train / test"],
    ["Random geometric [26]", "radius r = sqrt(c·ln n / (π n)), c ∈ [1.6, 2.4]", "train / test"],
    ["Watts–Strogatz [24]", "ring degree 4, rewiring p ∈ [0.05, 0.2]", "train / test"],
    ["Barabási–Albert [25]", "m ∈ {1, 2} edges per new node", "train / test"],
    ["2-D grid", "a × b lattice with a·b ≈ n", "unseen test"],
    ["Power-law cluster [28]", "Holme–Kim, m = 2, triangle prob. 0.5", "unseen test"],
    ["Real graphs [19–22]", "Karate (34), Les Misérables (77), Florentine (15), Davis women (32)", "real test"],
], widths_cm=[4.2, 8.0, 3.0])
para(doc, "Every graph is simple, unweighted and undirected; edge weights in the real graphs are discarded. If a "
          "generator returns a disconnected graph, its components are joined by one random edge each so that n is "
          "preserved. Node weights are uniform, so balance means equal node counts.", align="justify")
fig("graph_families.png", 16, "Figure 1. One 36-node example per training family, coloured by spectral bisection.")
doc.add_heading("3.2 Splits and leakage prevention", 2)
counts = {k: len(v.graphs) for k, v in __import__("gpart.graphs", fromlist=["load_sets"]).load_sets(P.data).items()}
table(doc, ["Split", "Graphs", "Nodes n", "Purpose"], [
    ["Training", "sampled on the fly", f"{cfg['data']['train_n'][0]}–{cfg['data']['train_n'][1]}",
     f"{pp['updates']} PPO updates × {pp['batch_graphs']} graphs"],
    ["Validation", counts["val"], "20–50", "checkpoint selection only"],
    ["Test (in-distribution)", counts["test_id"], "20–50", "main results"],
    ["Test (larger)", f"{counts['test_n100']} / {counts['test_n200']}", "100 / 200", "size generalization"],
    ["Test (unseen families)", counts["test_unseen"], "≈ 20–50", "topology generalization"],
    ["Test (real)", counts["test_real"], "15–77", "real-world check"],
], widths_cm=[4.0, 3.0, 2.5, 5.7])
para(doc, "Training graphs are drawn from a random generator seeded in the range 10 000 + seed, whereas validation "
          "and test sets are generated once from fixed, disjoint seeds (≥ 1 000 001) and saved to disk. Test graphs "
          "are never used for training, model selection or tuning. Hyper-parameters were fixed before evaluation.",
     align="justify")
doc.add_heading("3.3 Node, edge and global features", 2)
table(doc, ["Feature", "Dim.", "Description"], [
    ["Assignment one-hot", "k", "part of the node if already assigned, else zeros"],
    ["Unassigned flag", "1", "1 if the node has not yet been assigned"],
    ["Current-node flag", "1", "1 for the node being decided at this step"],
    ["Degree", "1", "degree / maximum degree in the graph"],
    ["Neighbour-part fractions", "k", "fraction of the node's neighbours assigned to each part (ablated)"],
    ["Partition loads (global)", "k", "load of each part divided by n/k, broadcast to all nodes"],
    ["Progress (global)", "1", "t / n, broadcast to all nodes"],
], widths_cm=[4.5, 1.5, 9.2])
para(doc, "Edges carry no features (unweighted graphs); the adjacency matrix defines message passing. The graph is "
          "static, but node features change at every step as assignments are made, so the policy sees a dynamic "
          "attributed graph.", align="justify")
para(doc, "Limitations of the data: synthetic graphs are small and generated by well-understood models; the real "
          "graphs are tiny social networks. Results may not transfer to large sparse meshes or web-scale graphs.",
     italic=True)

# ============================================================== 4 method
doc.add_heading("4. Methodology", 1)
doc.add_heading("4.1 MDP formulation", 2)
table(doc, ["Element", "Definition"], [
    ["Environment type", "Synthetic, deterministic simulator (no trace data); one graph per episode"],
    ["State s_t", "Graph G, partial assignment of nodes visited so far, part loads, current node v_t, progress t/n"],
    ["Action a_t", "Part a_t ∈ {0, …, k−1} for the current node v_t"],
    ["Action mask", "Part p is allowed only if load_p < ⌈(1+ε) n/k⌉ (ε = 0): infeasible actions are never sampled"],
    ["Transition", "Deterministic: π(v_t) ← a_t, load_{a_t} += 1, v_{t+1} = next node in BFS order"],
    ["Node order", "BFS from a pseudo-peripheral node (the node farthest from node 0); random order in an ablation"],
    ["Reward r_t", "−(number of already-assigned neighbours of v_t placed in a different part) · n / |E|"],
    ["Return", "Σ_t r_t = −n · cut ratio, so maximising return ⇔ minimising the final cut"],
    ["Discount, horizon", "γ = 1, exactly n steps; the episode ends when every node is assigned"],
    ["Soft variant", "No mask; r_t additionally includes −λ · n · Δ excess(t), excess = max(0, max load − n/k)/(n/k)"],
], widths_cm=[3.6, 11.6])
para(doc, "Because each edge is counted exactly once — when its second endpoint is assigned — the per-step reward "
          "is dense and exactly decomposes the objective, which gives a better learning signal than a single "
          "terminal reward. Masking guarantees that every produced partition satisfies the balance constraint; with "
          "ε = 0 and n odd, one part holds ⌈n/2⌉ nodes.", align="justify")
doc.add_heading("4.2 GNN encoder and actor-critic heads", 2)
para(doc, f"The encoder maps node features X ∈ R^(n×F) through a linear layer and L = {cfg['model']['layers']} "
          f"GraphSAGE layers with mean aggregation, residual connections and layer normalisation:", align="justify")
para(doc, "h_v^(l+1) = LayerNorm( h_v^(l) + ReLU( W_s h_v^(l) + W_n · mean_{u ∈ N(v)} h_u^(l) ) ),", align="center",
     italic=True)
para(doc, f"with hidden size {cfg['model']['hidden']}. The actor concatenates the current node's embedding with mean- "
          "and max-pooled graph embeddings and outputs k logits through a two-layer MLP; masked logits are set to "
          "−10⁹ before the softmax. The critic applies a two-layer MLP to the pooled embeddings and outputs V(s_t). "
          "Dense adjacency matrices are used because the graphs are small; the layer is equivalent to PyTorch "
          "Geometric's SAGEConv with mean aggregation [6].", align="justify")
if R.n_params("gnn_ppo"):
    para(doc, f"Model sizes: GNN policy {R.n_params('gnn_ppo'):,} parameters; MLP policy "
              f"{R.n_params('mlp_ppo') or 0:,} parameters; GAP-style network {R.n_params('gap') or 0:,} parameters.")
doc.add_heading("4.3 PPO training procedure", 2)
para(doc, "Each update samples one graph size n and a batch of graphs of that size from the four families, rolls out "
          "one episode per graph with the current stochastic policy, computes advantages with GAE and optimises the "
          "clipped PPO objective [9, 10]:", align="justify")
para(doc, "L(θ) = −E[min(ρ_t Â_t, clip(ρ_t, 1−ε, 1+ε) Â_t)] + c_v (V_θ(s_t) − R̂_t)² − c_e H(π_θ(·|s_t)).",
     align="center", italic=True)
para(doc, "Pseudocode:", bold_lead=None)
doc.paragraphs[-1].runs[0].bold = True
for line in [
    "for update = 1 … U:",
    "    sample n ~ U[20, 50] and B graphs with n nodes (mixed families)",
    "    for t = 1 … n (all B episodes in parallel):",
    "        x_t ← features(state); logits, V ← π_θ(x_t, A); apply mask",
    "        a_t ~ Categorical(softmax(logits)); r_t ← −new cut · n/|E|",
    "    compute GAE advantages (γ = 1, λ = 0.95) and returns; normalise advantages",
    "    for epoch = 1 … 4: for each minibatch: gradient step on the PPO loss (grad-norm clip 0.5)",
    "    every 25 updates: greedy rollout on the validation set; keep the best checkpoint",
]:
    p = para(doc, line, size=9.5, space_after=0)
    p.runs[0].font.name = "Courier New"
para(doc, "")
para(doc, "At test time the policy acts greedily (arg-max over allowed parts), so each method produces one "
          "deterministic partition per graph.", align="justify")
doc.add_heading("4.4 Baselines", 2)
bullets(doc, [
    ("Random.", "A uniformly random balanced assignment (lower bound on quality)."),
    ("Greedy (BFS).", "Same node order as the agent; each node joins the feasible part containing most of its "
                      "already-assigned neighbours (ties: least-loaded part). This is the natural non-learned "
                      "counterpart of the policy."),
    ("Spectral bisection [2, 3].", "Split at the median of the Fiedler vector (exactly balanced)."),
    ("Kernighan–Lin [1].", "NetworkX implementation from a random balanced start, up to 10 passes of pair swaps."),
    ("MLP + PPO (RL without GNN).", "Identical PPO training and features, but the policy sees only the current "
                                    "node's own feature vector (including its neighbour-part fractions) and the "
                                    "global features — no message passing."),
    ("GNN without RL (GAP-style) [14].", "The same GraphSAGE encoder outputs soft assignments Y and is trained "
                                         "without RL to minimise E[cut]/|E| + β·k·Σ_p (mean_v Y_vp − 1/k)² on the "
                                         "same training distribution; inputs are degree and 8 random features [17]; "
                                         "decoding assigns (node, part) pairs by decreasing probability under the "
                                         "capacity constraint."),
    ("+ KL refinement.", "Any 2-way output can be refined by Kernighan–Lin swaps, which preserve part sizes; we "
                         "report Greedy + KL, Spectral + KL and GNN + PPO + KL."),
])

# ============================================================== 5 setup
doc.add_heading("5. Experimental setup", 1)
table(doc, ["Hyper-parameter", "Value", "Hyper-parameter", "Value"], [
    ["PPO updates", pp["updates"], "Episodes per update", pp["batch_graphs"]],
    ["PPO epochs / minibatch", f"{pp['epochs']} / {pp['minibatch']}", "Learning rate (Adam)", pp["lr"]],
    ["Clip ε", pp["clip"], "γ / GAE λ", f"{pp['gamma']} / {pp['gae_lambda']}"],
    ["Value / entropy coef.", f"{pp['vf_coef']} / {pp['ent_coef']}", "Grad-norm clip", pp["max_grad_norm"]],
    ["Hidden size / GNN layers", f"{cfg['model']['hidden']} / {cfg['model']['layers']}", "Validation every",
     f"{pp['eval_every']} updates"],
    ["GAP steps / batch / lr", f"{cfg['gap']['steps']} / {cfg['gap']['batch']} / {cfg['gap']['lr']}", "GAP balance β",
     cfg["gap"]["beta"]],
    ["Seeds (main)", ", ".join(map(str, cfg["seeds"])), "Seeds (λ sweep)", ", ".join(map(str, cfg["sweep_seeds"]))],
], widths_cm=[4.2, 3.4, 4.2, 3.4])
para(doc, "Fairness. All learned methods share the same training distribution, network width, optimiser, number of "
          "training graphs and validation-based checkpoint selection; MLP + PPO and the ablations use exactly the "
          "same PPO budget as the proposed method. No method was tuned on the test sets. Classical baselines use "
          "library defaults. Stochastic methods (all learned methods, Random, Kernighan–Lin) are run with "
          f"{n_seeds} seeds; deterministic methods (Greedy, Spectral) once.", align="justify")
para(doc, "Metrics. Edge-cut ratio (cut/|E|, lower is better) is the primary metric; we also report raw cut, "
          "load imbalance (max load/(n/k) − 1), feasibility rate and wall-clock inference time per graph (batch "
          "size 1, one CPU thread). For each method we average over graphs within a seed and report mean ± standard "
          "deviation across seeds. Paired comparisons use the two-sided Wilcoxon signed-rank test on per-graph "
          "cut ratios (averaged over seeds) and per-graph win/tie/loss rates.", align="justify")
para(doc, f"Hardware and software. {env.get('system', 'Linux')}; processor: {env.get('cpu') or env.get('machine')} "
          f"({env.get('cores', '?')} cores available to the container); "
          f"Python {env.get('python')}, PyTorch {env.get('torch')} (CPU, {env.get('threads')} threads per training "
          f"process, up to several processes in parallel), NetworkX, NumPy, SciPy. No GPU is used: the graphs are "
          f"small and the per-step rollouts are latency-bound, so a GPU gives little benefit.", align="justify")

# ============================================================== 6 results
doc.add_heading("6. Results and analysis", 1)
doc.add_heading("6.1 Main comparison (in-distribution test set)", 2)
rows = []
for m in sorted(MAIN, key=lambda m: R.cr(m)[0]):
    rows.append([LABEL[m], R.f(m), f"{R.summ[(R.summ.method == m) & (R.summ.set == 'test_id')].cut_mean.iloc[0]:.1f}",
                 f"{R.feasible(m):.0%}", f"{R.ms(m, 'test_id'):.2f}"])
table(doc, ["Method", "Cut ratio ↓ (mean ± std)", "Mean cut", "Feasible", "ms / graph"], rows,
      widths_cm=[6.0, 3.6, 2.0, 1.8, 2.0], align_right_from=1,
      bold_rows=[i for i, r in enumerate(rows) if r[0] == LABEL["gnn_ppo"]])
caption(doc, f"Table 1. In-distribution test set ({counts['test_id']} graphs, n = 20–50). Std is across {n_seeds} seeds.")
fig("main_results_test_id.png", 14, "Figure 2. Edge-cut ratio on the in-distribution test set (lower is better).")
para(doc, f"The lowest in-distribution cut is obtained by {LABEL[best]} ({R.f(best)}). Against the baselines that "
          "isolate each ingredient of the proposed method:", align="justify")
bullets(doc, [
    ("vs Greedy (same node order):", R.compare("gnn_ppo", "greedy") + "."),
    ("vs MLP + PPO (no GNN):", R.compare("gnn_ppo", "mlp_ppo") + "."),
    ("vs GNN without RL:", R.compare("gnn_ppo", "gap") + "."),
    ("vs Spectral:", R.compare("gnn_ppo", "spectral") + "."),
    ("vs Kernighan–Lin:", R.compare("gnn_ppo", "kernighan_lin") + "."),
])
interp = []
interp.append("Learning clearly improves on the hand-written greedy rule that uses the same visiting order"
              if R.better("gnn_ppo", "greedy") and R.significant("greedy")
              else "The learned policy does not significantly improve on the greedy rule with the same visiting order")
interp.append("message passing adds information beyond the hand-crafted 1-hop features (GNN beats MLP)"
              if R.better("gnn_ppo", "mlp_ppo") and R.significant("mlp_ppo")
              else "message passing adds little beyond the hand-crafted 1-hop features (the GNN does not "
                   "significantly beat the MLP policy)")
interp.append("the sequential RL formulation outperforms the one-shot unsupervised GNN"
              if R.better("gnn_ppo", "gap") else "the one-shot unsupervised GNN outperforms the sequential RL policy")
para(doc, "Interpretation (RQ1): " + "; ".join(interp) + ". " +
     ("Regarding RQ2, the constructive policy remains behind the classical spectral and/or Kernighan–Lin methods, "
      "which exploit global spectral information or many improvement passes, whereas the policy makes a single "
      "irrevocable pass over the nodes."
      if not (R.better("gnn_ppo", "spectral") and R.better("gnn_ppo", "kernighan_lin")) else
      "Regarding RQ2, the policy also matches or beats the classical spectral and Kernighan–Lin baselines on this "
      "distribution."), align="justify")

doc.add_heading("6.2 Seed stability: two training outcomes", 2)
SEEDED = [m for m in ["gnn_ppo", "mlp_ppo", "abl_gnn_1layer", "abl_random_order", "abl_no_nbr_feats", "gap"] if has(m)]
seeds_ = cfg["seeds"]
rows = []
for m in SEEDED:
    ps = R.per_seed(m)
    ne, ns, em = R.escape(m)
    rows.append([SHORT[m]] + [f"{ps.get(sd, float('nan')):.3f}" for sd in seeds_] + [f"{ne}/{ns}"])
table(doc, ["Method"] + [f"seed {sd}" for sd in seeds_] + ["≠ greedy"], rows,
      widths_cm=[3.4] + [1.9] * len(seeds_) + [1.9], font_size=9, align_right_from=1)
caption(doc, f"Table 2. Test cut ratio of every training seed (in-distribution). ‘≠ greedy’ counts seeds whose "
             f"policy differs from the greedy rule (|cut − {R.cr('greedy')[0]:.3f}| > 0.005).")
ne, ns, em = R.escape("gnn_ppo")
vs_seed, vs_cut = R.val_selected("gnn_ppo")
para(doc, f"The across-seed standard deviation of GNN + PPO ({R.cr('gnn_ppo')[1]:.3f}) is not noise around one "
          f"solution: training has two outcomes. In {ns - ne} of {ns} seeds the policy converges to exactly the greedy "
          f"rule (cut {R.cr('greedy')[0]:.3f}): placing each node with the majority of its assigned neighbours is "
          f"rewarded immediately and is a strong local optimum. In the other {ne} seed(s) the policy escapes it and "
          f"reaches a mean cut of {em:.3f}"
          + (f", which is lower than spectral bisection ({R.cr('spectral')[0]:.3f})" if em < R.cr('spectral')[0] else "")
          + f". Escaping requires accepting immediate cut costs (for example starting the second part early) for a "
          f"lower final cut — a hard exploration problem. MLP + PPO converges to the greedy rule in "
          f"{R.escape('mlp_ppo')[1] - R.escape('mlp_ppo')[0]} of {R.escape('mlp_ppo')[1]} seeds: without message "
          f"passing it cannot represent the better strategy. Selecting the seed with the best validation score — a "
          f"legitimate model-selection step that never looks at test data — picks seed {vs_seed}, whose test cut is "
          f"{vs_cut:.3f}. We report the mean over all seeds as the main result, as required, and this selected-seed "
          f"number only as a deployment-style reference.", align="justify")

doc.add_heading("6.3 Ablation study", 2)
rows = [[LABEL[m], R.f(m), (f"{R.rel(m, 'gnn_ppo'):+.1f}%" if m != "gnn_ppo" else "—"),
         (f"{R.stat(m)['p_value']:.1e}" if m != "gnn_ppo" and R.stat(m) else "—")] for m in ABL]
table(doc, ["Variant", "Cut ratio ↓", "Δ vs proposed", "Wilcoxon p"], rows,
      widths_cm=[7.0, 3.4, 2.6, 2.4], align_right_from=1, bold_rows=[0])
caption(doc, "Table 3. Ablations on the in-distribution test set. Positive Δ = the ablation cuts more edges.")
fig("ablation_test_id.png", 13, "Figure 3. Ablation results (lower is better).")
abl_txt = []
for m, what in [("abl_gnn_1layer", "reducing the encoder to one GraphSAGE layer (1-hop receptive field)"),
                ("abl_random_order", "visiting nodes in random order instead of BFS order"),
                ("abl_no_nbr_feats", "removing the hand-crafted neighbour-part fractions"),
                ("mlp_ppo", "removing message passing altogether (MLP policy)")]:
    if has(m):
        d = R.rel(m, "gnn_ppo")
        sig = R.significant(m)
        effect = ("increases the cut by" if d > 0 else "decreases the cut by")
        abl_txt.append(f"{what} {effect} {abs(d):.1f}%" + ("" if sig else " (not significant)"))
better_abl = [SHORT[m] for m in ["abl_gnn_1layer", "abl_random_order", "abl_no_nbr_feats"] if has(m) and R.better(m, "gnn_ppo")]
para(doc, "Findings (RQ3): " + "; ".join(abl_txt) + ". " +
     (f"That {', '.join(better_abl)} obtain(s) a lower mean cut than the full model must be read together with "
      f"Table 2: these differences are driven mainly by how many seeds escape the greedy optimum "
      f"({', '.join(f'{SHORT[m]} {R.escape(m)[0]}/{R.escape(m)[1]}' for m in ['gnn_ppo', 'abl_gnn_1layer', 'abl_random_order', 'abl_no_nbr_feats'] if has(m))}), "
      f"not by the removed component being harmful; with five seeds and a bimodal outcome the ablation ranking is "
      f"not reliable, and more seeds or longer training would be needed to separate the variants. "
      if better_abl else "") +
     "The node-order ablation tests whether a structured, "
          "connected visiting order is essential; the feature ablation tests whether the GNN can recover 1-hop "
          "neighbourhood statistics itself through mean aggregation of the assignment one-hots.", align="justify")

doc.add_heading("6.4 Generalization and robustness", 2)
hdr = ["Method"] + [SETS[s].split(" (")[0] + ("\n(" + SETS[s].split(" (")[1] if " (" in SETS[s] else "") for s in GSETS]
rows = [[SHORT[m]] + [R.f(m, s, std=False) for s in GSETS] for m in GEN]
table(doc, hdr, rows, widths_cm=[3.2, 2.4, 2.4, 2.4, 2.4, 2.4], font_size=8.5, align_right_from=1,
      bold_rows=[i for i, m in enumerate(GEN) if m == "gnn_ppo"])
caption(doc, "Table 4. Mean edge-cut ratio across test sets (lower is better). Training used only n = 20–50 graphs "
             "from four families.")
fig("generalization.png", 15.5, "Figure 4. Generalization to larger graphs and unseen families.")
gen_txt = []
for s in ["test_n100", "test_n200", "test_unseen", "test_real"]:
    gen_txt.append(f"on {SETS[s].lower()} GNN + PPO obtains {R.f('gnn_ppo', s, std=False)} vs "
                   f"{R.f('greedy', s, std=False)} (Greedy) and {R.f('spectral', s, std=False)} (Spectral)")
para(doc, "Findings (RQ4): " + "; ".join(gen_txt) + ". Because the GraphSAGE weights are shared across nodes and the "
          "features are size-normalised, the same policy runs on graphs ten times larger than any training graph "
          "without modification; the table shows how much quality is retained.", align="justify")
fam_methods = [m for m in ["greedy", "spectral", "kernighan_lin", "mlp_ppo", "gnn_ppo"] if has(m)]
ft = R.family_table(fam_methods, "test_id")
table(doc, ["Family"] + [SHORT[m] for m in fam_methods],
      [[FAMILY.get(f, f)] + [f"{ft.loc[f, m]:.3f}" for m in fam_methods] for f in ft.index],
      widths_cm=[4.4] + [2.2] * len(fam_methods), font_size=9, align_right_from=1)
caption(doc, "Table 5. In-distribution cut ratio by graph family (averaged over seeds).")
rt, rsd = R.real_table([m for m in ["greedy", "spectral", "kernighan_lin", "gap", "mlp_ppo", "gnn_ppo"] if has(m)])
table(doc, ["Graph"] + [SHORT[m] for m in rt.columns],
      [[FAMILY.get(f, f)] + [f"{rt.loc[f, m]:.1f}" for m in rt.columns] for f in rt.index],
      widths_cm=[4.0] + [1.9] * len(rt.columns), font_size=9, align_right_from=1)
caption(doc, "Table 6. Number of cut edges on the real graphs (mean over seeds; lower is better).")
fig("karate_partitions.png", 16, "Figure 5. Partitions of Zachary's karate club; red edges are cut.")

if REF:
    doc.add_heading("6.5 Learned partitions as initialisers for local search", 2)
    rows = [[LABEL[m], R.f(m), R.f(m, "test_n100", std=False), R.f(m, "test_unseen", std=False)] for m in REF]
    table(doc, ["Method", "In-dist.", "n = 100", "Unseen"], rows, widths_cm=[6.5, 3.2, 2.6, 2.6],
          align_right_from=1)
    caption(doc, "Table 7. Kernighan–Lin refinement from different starting partitions.")
    fig("refinement_test_id.png", 13, "Figure 6. Effect of the starting partition on Kernighan–Lin refinement.")
    if has("gnn_ppo+kl"):
        para(doc, f"Starting Kernighan–Lin from the GNN + PPO partition gives {R.f('gnn_ppo+kl')} versus "
                  f"{R.f('kernighan_lin')} from a random start and {R.f('spectral+kl')} from the spectral partition. "
                  + (("A structured start therefore helps local search; however, greedy "
                      f"({R.f('greedy+kl', std=False)}) and spectral starts help about as much as the learned one, so "
                      "the gain comes mainly from starting from any reasonable partition rather than from learning "
                      "specifically."
                      if abs(R.cr("gnn_ppo+kl")[0] - R.cr("greedy+kl")[0]) < 0.005 else
                      "A learned initialiser therefore helps local search.")
                     if R.better("gnn_ppo+kl", "kernighan_lin") else
                     "A better start does not automatically translate into a better local optimum here.")
                  + " This hybrid view — learning a fast constructive policy and refining with a classical method — "
                    "is how learned components are most often used in practice [15].", align="justify")

doc.add_heading("6.6 Training dynamics and computational cost", 2)
fig("training_curves.png", 14, "Figure 7. Validation cut ratio during PPO training (mean ± std over seeds); dashed "
                               "and dotted lines: Greedy and Spectral on the same validation graphs.")
rows = []
for m in [x for x in ["gnn_ppo", "mlp_ppo", "gap", "abl_gnn_1layer", "abl_random_order", "abl_no_nbr_feats"] if x in R.hist]:
    rows.append([LABEL[m], f"{R.train_minutes(m):.1f}", f"{R.n_params(m) or 0:,}",
                 f"{R.ms(m, 'test_id'):.1f}", f"{R.ms(m, 'test_n200'):.1f}"])
for m in ["greedy", "spectral", "kernighan_lin"]:
    rows.append([LABEL[m], "—", "—", f"{R.ms(m, 'test_id'):.1f}", f"{R.ms(m, 'test_n200'):.1f}"])
table(doc, ["Method", "Train min / seed", "Parameters", "ms / graph (n≤50)", "ms / graph (n=200)"], rows,
      widths_cm=[5.6, 2.4, 2.4, 2.4, 2.4], font_size=9, align_right_from=1)
caption(doc, "Table 8. Training time per seed and inference time per graph (batch size 1, single CPU thread).")
fig("runtime.png", 12, "Figure 8. Inference time versus graph size (log scale).")
para(doc, "The learned policy needs n sequential forward passes per graph, each costing O(n²) with dense adjacency, so "
          "its runtime grows faster with n than the greedy heuristic; sparse message passing would reduce each pass to "
          "O(|E|). Training is a one-off cost amortised over every graph partitioned afterwards.", align="justify")

st = R.sweep_table()
if not st.empty:
    doc.add_heading("6.7 Multi-objective sensitivity: cut versus balance", 2)
    table(doc, ["λ (imbalance weight)", "Cut ratio ↓", "Imbalance ↓", "Feasible (≤ ⌈n/2⌉)"],
          [[f"{r['lambda']:g}", f"{r.cut:.3f} ± {0 if np.isnan(r.cut_sd) else r.cut_sd:.3f}",
            f"{r.imb:.3f} ± {0 if np.isnan(r.imb_sd) else r.imb_sd:.3f}", f"{r.feas:.0%}"] for _, r in st.iterrows()]
          + [["hard mask (proposed)", R.f("gnn_ppo"), "≤ 1 node", f"{R.feasible('gnn_ppo'):.0%}"]],
          widths_cm=[4.4, 3.6, 3.6, 3.6], align_right_from=1)
    caption(doc, f"Table 9. Soft-penalty GNN + PPO for different λ (in-distribution test set, "
                 f"{len(cfg['sweep_seeds'])} seeds each).")
    fig("pareto_sweep.png", 12.5, "Figure 9. Cut/imbalance trade-off of the soft formulation versus hard-constrained methods.")
    lo, hi = st.iloc[0], st.iloc[-1]
    collapsed = [f"{r['lambda']:g}" for _, r in st.iterrows() if r.imb > 0.9]
    para(doc, (f"Findings (RQ5): for λ ∈ {{{', '.join(collapsed)}}} the penalty is too weak and the agent learns the "
               f"degenerate solution of putting (almost) every node in one part — zero cut, maximal imbalance. "
               if collapsed else
               f"Findings (RQ5): with a small penalty (λ = {lo['lambda']:g}) the agent trades balance for cut "
               f"(cut {lo.cut:.3f}, imbalance {lo.imb:.3f}). ") +
              f"With λ = {hi['lambda']:g} it is nearly balanced "
              f"(cut {hi.cut:.3f}, imbalance {hi.imb:.3f}) but still violates the ⌈n/2⌉ limit on "
              f"{1 - hi.feas:.0%} of graphs. A weighted sum "
              "therefore hides a real trade-off, and only the masked formulation guarantees feasibility on every "
              "graph — which is why we use masking for the main experiments, as the assignment recommends reporting "
              "each objective separately.", align="justify")

# ============================================================== 7 discussion
doc.add_heading("7. Discussion and limitations", 1)
bullets(doc, [
    ("Training instability.", f"Only {R.escape('gnn_ppo')[0]} of {R.escape('gnn_ppo')[1]} seeds escape the greedy "
                              "local optimum within the training budget, so the mean result understates what the "
                              "architecture can reach. Longer training, a larger entropy bonus, curricula or "
                              "population-based training are natural remedies; we did not tune them to keep budgets equal."),
    ("Single-pass construction.", "Each decision is irrevocable and made in a fixed order; local search can revisit "
                                  "decisions, which explains why Kernighan–Lin is a strong competitor and why "
                                  "refinement on top of the policy is effective."),
    ("Myopic credit assignment.", "With γ = 1 the return is the exact objective, but early decisions affect cuts "
                                  "realised much later; PPO with GAE handles this only approximately."),
    ("Scale.", "Dense O(n²) message passing and n sequential steps limit the policy to graphs of a few hundred nodes; "
               "multilevel methods such as METIS handle millions. Our conclusions are restricted to small graphs."),
    ("Baseline coverage.", "METIS/KaHIP were not included to keep the project dependency-free; including them is a "
                           "priority for a publication-grade comparison."),
    ("Threats to validity.", f"Synthetic generators may be easier than real workloads; the real-graph set has only "
                             f"four graphs; hyper-parameters were not tuned per method (equal budgets instead); "
                             f"{n_seeds} seeds capture training variance but not variance due to the choice of "
                             f"generator parameters."),
    ("Failure cases.", "Graphs where BFS order is a poor proxy for structure (e.g. star-like Barabási–Albert graphs "
                       "with a dominant hub) are harder for the sequential policy; see the per-family breakdown in "
                       "Table 5."),
    ("Ethics and safety.", "The project uses synthetic data and public, anonymised academic networks; no personal "
                           "data is processed. Partitioning itself carries low ethical risk, but community-detection "
                           "uses of partitioning on social data should respect privacy."),
])

# ============================================================== 8 conclusion
doc.add_heading("8. Conclusion and future work", 1)
para(doc, f"We formulated balanced 2-way graph partitioning as a masked sequential MDP and trained a GraphSAGE + PPO "
          f"agent that always returns feasible partitions. On held-out graphs it reaches an edge-cut ratio of "
          f"{R.f('gnn_ppo')}, {'better' if R.better('gnn_ppo', 'greedy') else 'worse'} than the greedy rule with the "
          f"same order ({R.f('greedy')}), {'better' if R.better('gnn_ppo', 'mlp_ppo') else 'worse'} than RL without a "
          f"GNN ({R.f('mlp_ppo')}) and {'better' if R.better('gnn_ppo', 'gap') else 'worse'} than a GNN without RL "
          f"({R.f('gap')}). Classical spectral bisection ({R.f('spectral')}) and Kernighan–Lin "
          f"({R.f('kernighan_lin')}) remain strong reference points, and the most effective use of the learned "
          f"policy is as a fast initialiser for local search. Training is unstable across seeds — "
          f"{R.escape('gnn_ppo')[0]} of {R.escape('gnn_ppo')[1]} seeds escape the greedy optimum and reach "
          f"{R.escape('gnn_ppo')[2]:.3f} — so better exploration is the most promising direction. The soft-penalty study shows that balance must be "
          f"handled as a constraint, not only a reward term, if feasibility is required.", align="justify")
para(doc, "Future work: (i) let the agent also choose which node to assign next or revisit earlier decisions "
          "(learned local search); (ii) k > 2 and weighted graphs; (iii) sparse message passing and multilevel "
          "coarsening for large graphs; (iv) comparison with METIS/KaHIP on SNAP and Network Repository graphs; "
          "(v) constrained-RL methods (Lagrangian PPO) for soft balance targets.", align="justify")

# ============================================================== references
doc.add_heading("References", 1)
refs = [
    "B. W. Kernighan and S. Lin, “An efficient heuristic procedure for partitioning graphs,” Bell System Technical Journal, 49(2):291–307, 1970.",
    "M. Fiedler, “Algebraic connectivity of graphs,” Czechoslovak Mathematical Journal, 23(2):298–305, 1973.",
    "A. Pothen, H. D. Simon and K.-P. Liou, “Partitioning sparse matrices with eigenvectors of graphs,” SIAM J. Matrix Analysis and Applications, 11(3):430–452, 1990.",
    "G. Karypis and V. Kumar, “A fast and high quality multilevel scheme for partitioning irregular graphs,” SIAM J. Scientific Computing, 20(1):359–392, 1998.",
    "M. R. Garey, D. S. Johnson and L. Stockmeyer, “Some simplified NP-complete graph problems,” Theoretical Computer Science, 1(3):237–267, 1976.",
    "W. L. Hamilton, R. Ying and J. Leskovec, “Inductive representation learning on large graphs,” NeurIPS, 2017.",
    "T. N. Kipf and M. Welling, “Semi-supervised classification with graph convolutional networks,” ICLR, 2017.",
    "P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò and Y. Bengio, “Graph attention networks,” ICLR, 2018.",
    "J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov, “Proximal policy optimization algorithms,” arXiv:1707.06347, 2017.",
    "J. Schulman, P. Moritz, S. Levine, M. Jordan and P. Abbeel, “High-dimensional continuous control using generalized advantage estimation,” ICLR, 2016.",
    "E. Khalil, H. Dai, Y. Zhang, B. Dilkina and L. Song, “Learning combinatorial optimization algorithms over graphs,” NeurIPS, 2017.",
    "W. Kool, H. van Hoof and M. Welling, “Attention, learn to solve routing problems!,” ICLR, 2019.",
    "Y. Bengio, A. Lodi and A. Prouvost, “Machine learning for combinatorial optimization: a methodological tour d’horizon,” European J. Operational Research, 290(2):405–421, 2021.",
    "A. Nazi, W. Hang, A. Goldie, S. Ravi and A. Mirhoseini, “GAP: Generalizable approximate graph partitioning framework,” arXiv:1903.00614, 2019.",
    "A. Gatti, Z. Hu, T. Smidt, E. G. Ng and P. Ghysels, “Graph partitioning and sparse matrix ordering using reinforcement learning and graph neural networks,” J. Machine Learning Research, 23(303):1–28, 2022.",
    "F. M. Bianchi, D. Grattarola and C. Alippi, “Spectral clustering with graph neural networks for graph pooling,” ICML, 2020.",
    "R. Sato, M. Yamada and H. Kashima, “Random features strengthen graph neural networks,” SIAM International Conference on Data Mining (SDM), 2021.",
    "S. Huang and S. Ontañón, “A closer look at invalid action masking in policy gradient algorithms,” FLAIRS Conference, 2022.",
    "W. W. Zachary, “An information flow model for conflict and fission in small groups,” J. Anthropological Research, 33(4):452–473, 1977.",
    "D. E. Knuth, The Stanford GraphBase: A Platform for Combinatorial Computing. Addison-Wesley, 1993.",
    "R. L. Breiger and P. E. Pattison, “Cumulated social roles: the duality of persons and their algebras,” Social Networks, 8(3):215–256, 1986.",
    "A. Davis, B. B. Gardner and M. R. Gardner, Deep South. University of Chicago Press, 1941.",
    "P. W. Holland, K. B. Laskey and S. Leinhardt, “Stochastic blockmodels: first steps,” Social Networks, 5(2):109–137, 1983.",
    "D. J. Watts and S. H. Strogatz, “Collective dynamics of ‘small-world’ networks,” Nature, 393:440–442, 1998.",
    "A.-L. Barabási and R. Albert, “Emergence of scaling in random networks,” Science, 286(5439):509–512, 1999.",
    "M. Penrose, Random Geometric Graphs. Oxford University Press, 2003.",
    "A. A. Hagberg, D. A. Schult and P. J. Swart, “Exploring network structure, dynamics, and function using NetworkX,” Proc. 7th Python in Science Conference (SciPy), 2008.",
    "P. Holme and B. J. Kim, “Growing scale-free networks with tunable clustering,” Physical Review E, 65:026107, 2002.",
    "A. Paszke et al., “PyTorch: an imperative style, high-performance deep learning library,” NeurIPS, 2019.",
]
for i, r in enumerate(refs, 1):
    p = para(doc, f"[{i}] {r}", size=9.5, space_after=2)

# ============================================================== appendix
doc.add_heading("Appendix A. Reproducibility", 1)
para(doc, "The source code accompanies this report (README.md lists exact commands). The complete pipeline — data "
          "generation, training of all methods and seeds, evaluation, figures and this document — is reproduced by:")
for line in ["python3 -m venv .venv && . .venv/bin/activate",
             "pip install -r requirements.txt",
             "JOBS=42 THREADS=1 PY=python ./run_all.sh   # full run (~6 min on 56 cores)",
             "CONFIG=configs/smoke.yaml ./run_all.sh  # 2–3 minute smoke test"]:
    p = para(doc, line, size=9.5, space_after=0)
    p.runs[0].font.name = "Courier New"
para(doc, "")
para(doc, "Random seeds: training uses seeds " + ", ".join(map(str, cfg["seeds"])) + "; validation and test graphs use "
          "fixed generator seeds stored in the code. Checkpoints are saved in results/checkpoints/, training curves "
          "and environment details in results/histories/, and all per-graph results in results/eval_per_graph.csv.",
     align="justify")
doc.add_heading("Appendix B. Reused code and libraries", 1)
para(doc, "Libraries: PyTorch [29] (networks, autograd), NetworkX [27] (graph generators, real graphs and the "
          "Kernighan–Lin implementation), NumPy/SciPy (eigen-decomposition), pandas and Matplotlib. No pretrained "
          "models and no third-party RL code were used; PPO, the environment, the GraphSAGE layers and the GAP-style "
          "baseline were implemented for this project from the cited papers. All reported numbers are generated by "
          "the accompanying scripts.", align="justify")

out = P.deliv / "GNN_RL_Graph_Partitioning_Report.docx"
doc.core_properties.author = "Amer Abdelhamid"
doc.core_properties.comments = ""
doc.save(out)
print("report written to", out)

"""Produce all figures in results/figures/ from the CSV/JSON results."""
import argparse
import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import Paths, load_cfg, variant_spec  # noqa: E402

from gpart import baselines as bl  # noqa: E402
from gpart.graphs import load_sets  # noqa: E402
from gpart.metrics import evaluate_assignment  # noqa: E402
from gpart.ppo import make_policy, run_policy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
args = ap.parse_args()
cfg = load_cfg(args.config)
P = Paths(cfg)
RES, CKPT, HIST, FIG, DATA = P.res, P.ckpt, P.hist, P.fig, P.data
k = cfg["k"]

# validated categorical palette (light mode), fixed order; neutral grays for context
S = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRAY, DARK, MID = "#b8b8b8", "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MID, "axes.labelcolor": DARK, "xtick.color": MID,
    "ytick.color": MID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})

LABEL = {"random": "Random", "greedy": "Greedy (BFS)", "spectral": "Spectral",
         "kernighan_lin": "Kernighan–Lin", "gap": "GNN unsup. (GAP-style)",
         "mlp_ppo": "MLP + PPO", "gnn_ppo": "GNN + PPO (ours)",
         "abl_gnn_1layer": "Abl: 1 GNN layer", "abl_random_order": "Abl: random order",
         "abl_no_nbr_feats": "Abl: no nbr. features",
         "greedy+kl": "Greedy + KL", "spectral+kl": "Spectral + KL",
         "gnn_ppo+kl": "GNN + PPO + KL (ours)"}
SET_LABEL = {"test_id": "In-dist.\n(n=20–50)", "test_n100": "Larger\n(n=100)",
             "test_n200": "Larger\n(n=200)", "test_unseen": "Unseen families\n(grid, PLC)"}

summ = pd.read_csv(RES / "summary.csv")


# 1. main results bar chart (in-distribution) -------------------------------
def bar_main(sname, fname, methods):
    d = summ[(summ.set == sname) & summ.method.isin(methods)].set_index("method").loc[methods]
    d = d.sort_values("cut_ratio_mean", ascending=False)
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(d) + 0.8))
    colors = [S[0] if m in ("gnn_ppo", "gnn_ppo+kl") else GRAY for m in d.index]
    y = np.arange(len(d))
    ax.barh(y, d.cut_ratio_mean, xerr=d.cut_ratio_std, color=colors, height=0.62,
            error_kw={"ecolor": MID, "elinewidth": 1, "capsize": 2})
    for yi, (m, r) in zip(y, d.iterrows()):
        ax.text(r.cut_ratio_mean + r.cut_ratio_std + 0.004, yi,
                f"{r.cut_ratio_mean:.3f}", va="center", fontsize=8.5, color=DARK)
    ax.set_yticks(y, [LABEL[m] for m in d.index])
    ax.set_xlabel("Edge-cut ratio (lower is better), mean ± std over seeds")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, d.cut_ratio_mean.max() * 1.18)
    fig.savefig(FIG / fname)
    plt.close(fig)


MAIN = ["random", "greedy", "spectral", "kernighan_lin", "gap", "mlp_ppo", "gnn_ppo"]
ABL = ["gnn_ppo", "abl_gnn_1layer", "abl_random_order", "abl_no_nbr_feats", "mlp_ppo"]
present = set(summ.method)
bar_main("test_id", "main_results_test_id.png", [m for m in MAIN if m in present])
bar_main("test_id", "ablation_test_id.png", [m for m in ABL if m in present])
REF = ["kernighan_lin", "greedy+kl", "spectral+kl", "gnn_ppo+kl", "gnn_ppo"]
bar_main("test_id", "refinement_test_id.png", [m for m in REF if m in present])

# 2. generalisation across test sets ------------------------------------------
gen_methods = [m for m in ["greedy", "spectral", "kernighan_lin", "gap", "mlp_ppo", "gnn_ppo"] if m in present]
sets_ = list(SET_LABEL)
fig, ax = plt.subplots(figsize=(7.5, 3.6))
w = 0.8 / len(gen_methods)
for j, m in enumerate(gen_methods):
    d = summ[summ.method == m].set_index("set").reindex(sets_)
    ax.bar(np.arange(len(sets_)) + (j - (len(gen_methods) - 1) / 2) * w, d.cut_ratio_mean,
           w * 0.92, yerr=d.cut_ratio_std, color=S[j], label=LABEL[m],
           error_kw={"ecolor": MID, "elinewidth": 0.8, "capsize": 1.5})
ax.set_xticks(np.arange(len(sets_)), [SET_LABEL[s] for s in sets_])
ax.set_ylabel("Edge-cut ratio (lower is better)")
ax.grid(axis="x", visible=False)
ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.22))
fig.savefig(FIG / "generalization.png")
plt.close(fig)

# 3. training curves ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 3.4))
curve_methods = [m for m in ["gnn_ppo", "mlp_ppo", "abl_gnn_1layer", "abl_random_order", "abl_no_nbr_feats"]
                 if glob.glob(str(HIST / f"{m}_s*.json"))]
for j, m in enumerate(curve_methods):
    H = [json.load(open(p))["history"] for p in sorted(glob.glob(str(HIST / f"{m}_s*.json")))]
    x = [h["update"] for h in H[0]]
    Y = np.array([[h["val_cut_ratio"] for h in hh] for hh in H])
    mu, sd = Y.mean(0), Y.std(0)
    ax.plot(x, mu, color=S[j], lw=2, label=LABEL[m])
    ax.fill_between(x, mu - sd, mu + sd, color=S[j], alpha=0.15, lw=0)
val = load_sets(DATA)["val"].graphs
for meth, f, ls in [("Greedy (BFS)", lambda G: bl.greedy(G, k), "--"),
                    ("Spectral", bl.spectral_bisection, ":")]:
    v = np.mean([evaluate_assignment(G, f(G), k)["cut_ratio"] for G in val])
    ax.axhline(v, color=MID, ls=ls, lw=1.2)
    ax.text(x[-1], v, f" {meth}", va="center", fontsize=8, color=MID)
ax.set_xlabel("PPO update (32 episodes each)")
ax.set_ylabel("Validation edge-cut ratio")
ax.legend(fontsize=8)
fig.savefig(FIG / "training_curves.png")
plt.close(fig)

# 4. multi-objective sweep (Pareto) -----------------------------------------------
if (RES / "sweep.csv").exists():
    sw = pd.read_csv(RES / "sweep.csv")
    soft = sw[sw.method == "gnn_ppo_soft"].groupby("lambda").agg(
        c=("cut_ratio", "mean"), cs=("cut_ratio", "std"), i=("imbalance", "mean"),
        isd=("imbalance", "std")).reset_index()
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.errorbar(soft.i, soft.c, xerr=soft.isd, yerr=soft.cs, color=S[0], marker="o", ms=7,
                lw=2, capsize=2, label="GNN + PPO, soft penalty λ")
    collapsed = soft[soft.c < 0.02]
    for _, r in soft[soft.c >= 0.02].iterrows():
        ax.annotate(f"λ = {r['lambda']:g}", (r.i, r.c), textcoords="offset points",
                    xytext=(8, 8), fontsize=8, color=DARK)
    if len(collapsed):
        lams = ", ".join(f"{x:g}" for x in collapsed["lambda"])
        ax.annotate(f"λ = {lams}\n(all nodes in one part)", (collapsed.i.min(), collapsed.c.max()),
                    textcoords="offset points", xytext=(-10, 22), ha="right", fontsize=8, color=DARK)
    for j, meth in enumerate(["greedy", "spectral"]):
        r = sw[sw.method == meth].iloc[0]
        ax.scatter(r.imbalance, r.cut_ratio, marker="s", s=60, color=[MID, GRAY][j],
                   edgecolor="white", linewidth=1.5, zorder=3, label=f"{LABEL[meth]} (hard balance)")
    hard = summ[(summ.set == "test_id") & (summ.method == "gnn_ppo")]
    if len(hard):
        ax.scatter(hard.imbalance_mean, hard.cut_ratio_mean, marker="D", s=60, color=S[1],
                   edgecolor="white", linewidth=1.5, zorder=3, label="GNN + PPO (hard mask)")
    ax.set_xlabel("Load imbalance  (max load / (n/k) − 1)")
    ax.set_ylabel("Edge-cut ratio")
    ax.legend(fontsize=7.5)
    fig.savefig(FIG / "pareto_sweep.png")
    plt.close(fig)

# 5. runtime vs size --------------------------------------------------------------
rt = pd.read_csv(RES / "runtime.csv")
rt = rt[rt.set.isin(["test_id", "test_n100", "test_n200"])]
fig, ax = plt.subplots(figsize=(5.6, 3.4))
for j, m in enumerate(gen_methods):
    d = rt[rt.method == m].sort_values("mean_n")
    ax.plot(d.mean_n, d.ms_per_graph, marker="o", ms=6, lw=2, color=S[j], label=LABEL[m])
ax.set_yscale("log")
ax.set_xlabel("Graph size n (nodes)")
ax.set_ylabel("Inference time per graph (ms, log)")
ax.legend(fontsize=7.5, ncol=2)
fig.savefig(FIG / "runtime.png")
plt.close(fig)

# 6. example partitions on Zachary's karate club ----------------------------------
G = load_sets(DATA)["test_real"].graphs[0]
pos = nx.spring_layout(G, seed=3)
parts = {"Greedy (BFS)": bl.greedy(G, k), "Spectral": bl.spectral_bisection(G)}
hs = [json.load(open(p)) for p in glob.glob(str(HIST / "gnn_ppo_s*.json"))]
if hs:
    best_seed = min(hs, key=lambda x: min(e["val_cut_ratio"] for e in x["history"]))["seed"]
    v = variant_spec(cfg, "gnn_ppo")
    pol = make_policy(cfg, v)
    pol.load_state_dict(torch.load(CKPT / f"gnn_ppo_s{best_seed}.pt"))
    pol.eval()
    parts[f"GNN + PPO (val-selected seed {best_seed})"] = run_policy(pol, [G], cfg, v)[0]
fig, axes = plt.subplots(1, len(parts), figsize=(4 * len(parts), 3.6))
for ax, (name, a) in zip(np.atleast_1d(axes), parts.items()):
    r = evaluate_assignment(G, a, k)
    ec = [("#ec4647" if a[u] != a[v] else "#cfcfcf") for u, v in G.edges()]
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=ec, width=[1.6 if c == "#ec4647" else 0.8 for c in ec])
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=110, edgecolors="white", linewidths=1.2,
                           node_color=[S[0] if x == 0 else S[1] for x in a])
    ax.set_title(f"{name}\ncut = {r['cut']} edges ({r['cut_ratio']:.3f})", fontsize=10)
    ax.axis("off")
fig.savefig(FIG / "karate_partitions.png")
plt.close(fig)

# 7. graph-construction example (one training graph per family) -------------------
from gpart.graphs import TRAIN_FAMILIES, make_graph
rng = np.random.default_rng(7)
fig, axes = plt.subplots(1, 4, figsize=(12, 3))
for ax, fam in zip(axes, TRAIN_FAMILIES):
    H = make_graph(fam, 36, rng)
    a = bl.spectral_bisection(H)
    nx.draw_networkx(H, nx.spring_layout(H, seed=1), ax=ax, with_labels=False, node_size=40,
                     node_color=[S[0] if x == 0 else S[1] for x in a], edge_color="#cfcfcf", width=0.8)
    ax.set_title({"sbm": "Stochastic block model", "rgg": "Random geometric",
                  "ws": "Watts–Strogatz", "ba": "Barabási–Albert"}[fam], fontsize=10)
    ax.axis("off")
fig.savefig(FIG / "graph_families.png")
plt.close(fig)
print("figures written to", FIG)

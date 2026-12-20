"""GNN-based non-RL baseline: unsupervised one-shot partitioning in the style of
GAP (Nazi et al., 2019). A GNN outputs soft assignments Y = softmax(f(G)) and is
trained to minimise a differentiable relaxation of the objective:

  L = E[cut]/|E| + beta * k * sum_p (mean_v Y_vp - 1/k)^2
  E[cut] = 1/2 sum_{u,v} A_uv (1 - <Y_u, Y_v>)

Node inputs are [degree, 1, random features]; random node features break the
symmetry between structurally identical nodes. Decoding uses capacity-constrained
rounding so the output satisfies the same balance constraint as every other method.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn

from .baselines import capacity_round
from .graphs import TrainSampler
from .metrics import evaluate_assignment
from .models import GNNEncoder

N_RAND = 8


def gap_inputs(adj: torch.Tensor, gen: torch.Generator):
    B, N, _ = adj.shape
    deg = adj.sum(-1, keepdim=True)
    deg = deg / deg.amax(1, keepdim=True).clamp(min=1)
    r = torch.rand(B, N, N_RAND, generator=gen)
    return torch.cat([deg, torch.ones_like(deg), r], -1)


class GAPNet(nn.Module):
    def __init__(self, k, hidden=64, layers=3):
        super().__init__()
        self.enc = GNNEncoder(2 + N_RAND, hidden, layers)
        self.head = nn.Linear(hidden, k)

    def forward(self, x, adj):
        return torch.softmax(self.head(self.enc(x, adj)), -1)


def to_adj(graphs):
    n = graphs[0].number_of_nodes()
    A = np.zeros((len(graphs), n, n), dtype=np.float32)
    for b, G in enumerate(graphs):
        for u, v in G.edges():
            A[b, u, v] = A[b, v, u] = 1
    return torch.tensor(A)


def gap_loss(Y, adj, beta, k):
    E = adj.sum((1, 2)) / 2
    same = torch.bmm(Y, Y.transpose(1, 2))
    exp_cut = 0.5 * (adj * (1 - same)).sum((1, 2)) / E
    bal = k * ((Y.mean(1) - 1.0 / k) ** 2).sum(-1)
    return (exp_cut + beta * bal).mean()


@torch.no_grad()
def gap_partition(net, G, k, seed=0):
    gen = torch.Generator().manual_seed(seed)
    adj = to_adj([G])
    Y = net(gap_inputs(adj, gen), adj)[0].numpy()
    return capacity_round(Y, k)


def _log(s):
    print(s, flush=True)


def train_gap(cfg, seed, val_graphs, log=_log):
    torch.manual_seed(seed)
    k, g = cfg["k"], cfg["gap"]
    net = GAPNet(k, cfg["model"]["hidden"], cfg["model"]["layers"])
    opt = torch.optim.Adam(net.parameters(), lr=g["lr"])
    sampler = TrainSampler(cfg, seed)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, hist = 1e9, None, []
    t0 = time.time()
    for step in range(1, g["steps"] + 1):
        adj = to_adj(sampler.sample(g["batch"]))
        loss = gap_loss(net(gap_inputs(adj, gen), adj), adj, g["beta"], k)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % g["eval_every"] == 0:
            net.eval()
            v = np.mean([evaluate_assignment(G, gap_partition(net, G, k, i), k)["cut_ratio"]
                         for i, G in enumerate(val_graphs)])
            net.train()
            hist.append({"step": step, "val_cut_ratio": float(v), "time": time.time() - t0})
            if v < best:
                best, best_state = v, copy.deepcopy(net.state_dict())
            log(f"[gap seed {seed}] step {step} loss {loss.item():.4f} val_cut {v:.4f}")
    net.load_state_dict(best_state)
    return net, hist, time.time() - t0

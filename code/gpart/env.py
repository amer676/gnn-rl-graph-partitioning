"""Batched sequential graph-partitioning environment (MDP).

Episode: the n nodes of a graph are visited one at a time in a fixed order
(BFS from a pseudo-peripheral node by default). At step t the agent assigns the
current node to one of k partitions.

  state  : graph + current partial assignment + partition loads + current node
  action : partition id a in {0..k-1}
  mask   : (hard mode) a is allowed only if load[a] < cap = ceil((1+eps) n / k)
  reward : r_t = -(new cut edges created by this assignment) * n / |E|
           (soft mode adds  -lambda * n * delta(excess imbalance)  instead of a mask)
  done   : after n steps (every node assigned)
  gamma  : 1 (finite horizon; undiscounted return = -(n/|E|) * final cut)

The sum of rewards therefore equals exactly -n * cut_ratio (hard mode), so
maximizing return is equivalent to minimizing the final edge cut.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from .graphs import node_order


def num_features(k: int, use_nbr_feats: bool = True) -> int:
    return k + 3 + (k if use_nbr_feats else 0) + k + 1


class PartitionEnv:
    def __init__(self, graphs, k=2, eps=0.0, order="bfs", soft_lambda=None,
                 use_nbr_feats=True, rng=None, device="cpu"):
        ns = {G.number_of_nodes() for G in graphs}
        assert len(ns) == 1, "a batch must contain graphs of equal size"
        self.n = ns.pop()
        self.B = len(graphs)
        self.k = k
        self.device = device
        self.soft_lambda = soft_lambda
        self.use_nbr_feats = use_nbr_feats
        A = np.zeros((self.B, self.n, self.n), dtype=np.float32)
        orders = np.zeros((self.B, self.n), dtype=np.int64)
        for b, G in enumerate(graphs):
            for u, v in G.edges():
                A[b, u, v] = A[b, v, u] = 1.0
            orders[b] = node_order(G, order, rng)
        self.adj = torch.tensor(A, device=device)
        self.deg = self.adj.sum(-1)  # [B,N]
        self.E = self.adj.sum((1, 2)) / 2  # [B]
        self.maxdeg = self.deg.max(-1, keepdim=True).values.clamp(min=1)
        self.order = torch.tensor(orders, device=device)
        self.cap = self.n if soft_lambda is not None else math.ceil((1 + eps) * self.n / k)
        self.ideal = self.n / k
        self.reset()

    def reset(self):
        self.t = 0
        self.assign = torch.full((self.B, self.n), -1, dtype=torch.long, device=self.device)
        self.onehot = torch.zeros(self.B, self.n, self.k, device=self.device)
        self.loads = torch.zeros(self.B, self.k, device=self.device)
        self.cut = torch.zeros(self.B, device=self.device)
        return self.observe()

    @property
    def current(self):
        return self.order[:, self.t]

    def observe(self):
        B, N, k = self.B, self.n, self.k
        cur = self.current
        unassigned = (self.assign < 0).float().unsqueeze(-1)
        is_cur = torch.zeros(B, N, 1, device=self.device)
        is_cur[torch.arange(B), cur, 0] = 1.0
        feats = [self.onehot, unassigned, is_cur, (self.deg / self.maxdeg).unsqueeze(-1)]
        if self.use_nbr_feats:
            nbr = torch.bmm(self.adj, self.onehot) / self.deg.clamp(min=1).unsqueeze(-1)
            feats.append(nbr)
        glob = torch.cat([self.loads / self.ideal,
                          torch.full((B, 1), self.t / N, device=self.device)], -1)
        feats.append(glob.unsqueeze(1).expand(B, N, glob.shape[-1]))
        x = torch.cat(feats, -1)
        mask = self.loads < self.cap  # [B,k] True = allowed
        return x, cur, mask

    def step(self, action: torch.Tensor):
        B = self.B
        ar = torch.arange(B, device=self.device)
        cur = self.current
        # neighbours of cur already assigned, counted per partition
        nbr_cnt = torch.bmm(self.adj[ar, cur].unsqueeze(1), self.onehot).squeeze(1)  # [B,k]
        new_cut = nbr_cnt.sum(-1) - nbr_cnt[ar, action]
        old_excess = (self.loads.max(-1).values - self.ideal).clamp(min=0) / self.ideal
        self.assign[ar, cur] = action
        self.onehot[ar, cur, action] = 1.0
        self.loads[ar, action] += 1
        self.cut += new_cut
        reward = -new_cut * self.n / self.E
        if self.soft_lambda is not None:
            new_excess = (self.loads.max(-1).values - self.ideal).clamp(min=0) / self.ideal
            reward = reward - self.soft_lambda * self.n * (new_excess - old_excess)
        self.t += 1
        done = self.t >= self.n
        obs = None if done else self.observe()
        return obs, reward, done

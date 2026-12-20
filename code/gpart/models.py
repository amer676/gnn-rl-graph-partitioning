"""Policy/value networks.

GNNPolicy : dense GraphSAGE (mean aggregator) encoder + actor/critic heads.
MLPPolicy : same heads, but sees only the current node's features + global
            features (no message passing) -> "RL without a learned GNN encoder".

Graphs here are small (<= 200 nodes), so dense adjacency matrices are used
instead of PyTorch Geometric; the SAGE update is
    h_v' = LayerNorm( h_v + ReLU( W_s h_v + W_n mean_{u in N(v)} h_u ) ).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DenseSAGE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ws = nn.Linear(d, d)
        self.wn = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, h, adj_norm):
        return self.norm(h + torch.relu(self.ws(h) + self.wn(torch.bmm(adj_norm, h))))


class GNNEncoder(nn.Module):
    def __init__(self, in_dim, hidden=64, layers=3):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList([DenseSAGE(hidden) for _ in range(layers)])

    def forward(self, x, adj):
        adj_norm = adj / adj.sum(-1, keepdim=True).clamp(min=1)
        h = torch.relu(self.inp(x))
        for layer in self.layers:
            h = layer(h, adj_norm)
        return h


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class GNNPolicy(nn.Module):
    def __init__(self, in_dim, k, hidden=64, layers=3):
        super().__init__()
        self.enc = GNNEncoder(in_dim, hidden, layers)
        self.actor = mlp(3 * hidden, hidden, k)
        self.critic = mlp(2 * hidden, hidden, 1)

    def forward(self, x, adj, cur, mask):
        h = self.enc(x, adj)  # [B,N,H]
        B = x.shape[0]
        hc = h[torch.arange(B), cur]  # current-node embedding
        g_mean = h.mean(1)
        g_max = h.max(1).values
        logits = self.actor(torch.cat([hc, g_mean, g_max], -1))
        logits = logits.masked_fill(~mask, -1e9)
        value = self.critic(torch.cat([g_mean, g_max], -1)).squeeze(-1)
        return logits, value


class MLPPolicy(nn.Module):
    def __init__(self, in_dim, k, hidden=64, layers=None):
        super().__init__()
        self.actor = mlp(in_dim, hidden, k)
        self.critic = mlp(in_dim, hidden, 1)

    def forward(self, x, adj, cur, mask):
        xc = x[torch.arange(x.shape[0]), cur]  # current node's own features only
        logits = self.actor(xc).masked_fill(~mask, -1e9)
        return logits, self.critic(xc).squeeze(-1)


def build_policy(kind, in_dim, k, hidden, layers):
    if kind == "gnn":
        return GNNPolicy(in_dim, k, hidden, layers)
    if kind == "mlp":
        return MLPPolicy(in_dim, k, hidden)
    raise ValueError(kind)

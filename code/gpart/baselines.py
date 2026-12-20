"""Non-learned baselines. All return an assignment array (len n, values 0..k-1)
satisfying the same hard balance constraint as the RL environment
(each part holds at most ceil(n/k) nodes) unless stated otherwise."""
from __future__ import annotations

import math

import networkx as nx
import numpy as np
from scipy.sparse.linalg import eigsh
from scipy.linalg import eigh

from .graphs import node_order


def random_balanced(G, k, rng):
    n = G.number_of_nodes()
    a = np.arange(n) % k
    rng.shuffle(a)
    return a


def greedy(G, k, order="bfs", rng=None):
    """Visit nodes in the same order as the RL agent; put each node in the
    feasible partition holding most of its already-assigned neighbours
    (ties -> least-loaded partition, then lowest id)."""
    n = G.number_of_nodes()
    cap = math.ceil(n / k)
    a = -np.ones(n, dtype=int)
    loads = np.zeros(k, dtype=int)
    for v in node_order(G, order, rng):
        cnt = np.zeros(k)
        for u in G.neighbors(v):
            if a[u] >= 0:
                cnt[a[u]] += 1
        best, key = None, None
        for p in range(k):
            if loads[p] >= cap:
                continue
            kk = (cnt[p], -loads[p], -p)
            if key is None or kk > key:
                best, key = p, kk
        a[v] = best
        loads[best] += 1
    return a


def spectral_bisection(G):
    """Fiedler-vector bisection, split at the median -> exactly balanced."""
    n = G.number_of_nodes()
    L = nx.laplacian_matrix(G, nodelist=range(n)).astype(float)
    if n < 300:
        _, vecs = eigh(L.toarray())
    else:
        _, vecs = eigsh(L, k=2, which="SM")
    f = vecs[:, 1]
    a = np.zeros(n, dtype=int)
    a[np.argsort(f, kind="stable")[: n // 2]] = 1  # part 1 gets floor(n/2)
    return a


def kernighan_lin(G, seed):
    """NetworkX Kernighan-Lin bisection (swap-based, keeps the balanced split
    of its random initial partition)."""
    n = G.number_of_nodes()
    A, _ = nx.algorithms.community.kernighan_lin_bisection(G, seed=int(seed), max_iter=10)
    a = np.zeros(n, dtype=int)
    a[list(A)] = 1
    return a


def kl_refine(G, a, seed=0):
    """Refine any 2-way assignment with Kernighan-Lin swaps (sizes preserved)."""
    a = np.asarray(a)
    n = G.number_of_nodes()
    part = ({v for v in range(n) if a[v] == 0}, {v for v in range(n) if a[v] != 0})
    if not part[0] or not part[1]:
        return a
    A, _ = nx.algorithms.community.kernighan_lin_bisection(G, partition=part, max_iter=10,
                                                            seed=int(seed))
    out = np.ones(n, dtype=int)
    out[list(A)] = 0
    return out


def capacity_round(prob: np.ndarray, k: int) -> np.ndarray:
    """Turn soft assignments [n,k] into a balanced hard assignment: assign
    (node, part) pairs greedily by descending probability with capacity ceil(n/k)."""
    n = prob.shape[0]
    cap = math.ceil(n / k)
    a = -np.ones(n, dtype=int)
    loads = np.zeros(k, dtype=int)
    for idx in np.argsort(-prob, axis=None, kind="stable"):
        v, p = divmod(int(idx), k)
        if a[v] < 0 and loads[p] < cap:
            a[v] = p
            loads[p] += 1
    return a

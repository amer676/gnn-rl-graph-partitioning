from __future__ import annotations

import math

import numpy as np


def evaluate_assignment(G, a, k):
    a = np.asarray(a)
    n, m = G.number_of_nodes(), G.number_of_edges()
    cut = sum(1 for u, v in G.edges() if a[u] != a[v])
    loads = np.bincount(a, minlength=k)
    ideal = n / k
    return {
        "cut": cut,
        "cut_ratio": cut / max(m, 1),
        "imbalance": loads.max() / ideal - 1.0,
        "feasible": bool(loads.max() <= math.ceil(n / k)),
    }

"""Graph generation and dataset construction.

All graphs are undirected, unweighted, simple and connected. Node weights are
uniform (1), so "balance" means equal numbers of nodes per partition.

Leakage prevention: training graphs are sampled on the fly from an RNG seeded
in the range [10_000, 20_000); validation and test sets are generated from fixed,
disjoint seed ranges (>= 1_000_000) and saved to disk once.
"""
from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np

TRAIN_FAMILIES = ["sbm", "rgg", "ws", "ba"]
UNSEEN_FAMILIES = ["grid", "plc"]


def _connect(G: nx.Graph, rng: np.random.Generator) -> nx.Graph:
    """Join connected components with one random edge each (keeps n fixed)."""
    comps = [list(c) for c in nx.connected_components(G)]
    if len(comps) <= 1:
        return G
    rng.shuffle(comps)
    for a, b in zip(comps[:-1], comps[1:]):
        G.add_edge(int(rng.choice(a)), int(rng.choice(b)))
    return G


def make_graph(family: str, n: int, rng: np.random.Generator) -> nx.Graph:
    s = int(rng.integers(0, 2**31 - 1))
    if family == "sbm":  # planted communities
        c = int(rng.integers(2, 5))
        sizes = [n // c + (1 if i < n % c else 0) for i in range(c)]
        p_in, p_out = rng.uniform(0.25, 0.45), rng.uniform(0.01, 0.05)
        P = [[p_in if i == j else p_out for j in range(c)] for i in range(c)]
        G = nx.stochastic_block_model(sizes, P, seed=s)
    elif family == "rgg":  # random geometric (mesh-like / spatial)
        r = math.sqrt(rng.uniform(1.6, 2.4) * math.log(n) / (math.pi * n))
        G = nx.random_geometric_graph(n, r, seed=s)
    elif family == "ws":  # small world
        G = nx.watts_strogatz_graph(n, 4, rng.uniform(0.05, 0.2), seed=s)
    elif family == "ba":  # scale free
        G = nx.barabasi_albert_graph(n, int(rng.integers(1, 3)), seed=s)
    elif family == "grid":  # unseen: 2-D lattice with ~n nodes
        a = max(3, int(round(math.sqrt(n))))
        b = max(3, int(round(n / a)))
        G = nx.convert_node_labels_to_integers(nx.grid_2d_graph(a, b))
    elif family == "plc":  # unseen: Holme-Kim power-law cluster graph
        G = nx.powerlaw_cluster_graph(n, 2, 0.5, seed=s)
    else:
        raise ValueError(family)
    G = nx.Graph(G)
    G.remove_edges_from(nx.selfloop_edges(G))
    G = nx.convert_node_labels_to_integers(G)
    for k in list(G.nodes):
        G.nodes[k].clear()
    return _connect(G, rng)


def real_graphs() -> dict[str, nx.Graph]:
    """Small real-world graphs bundled with NetworkX (no download needed)."""
    out = {
        "karate": nx.karate_club_graph(),
        "les_miserables": nx.les_miserables_graph(),
        "florentine": nx.florentine_families_graph(),
        "davis_women": nx.davis_southern_women_graph(),
    }
    clean = {}
    for k, G in out.items():
        H = nx.convert_node_labels_to_integers(nx.Graph(G))
        H = nx.Graph(H.edges())  # drop weights/attributes: unweighted problem
        clean[k] = H
    return clean


@dataclass
class GraphSet:
    name: str
    graphs: list
    families: list


def build_set(name: str, families, n_range, count, seed) -> GraphSet:
    rng = np.random.default_rng(seed)
    graphs, fams = [], []
    for i in range(count):
        fam = families[i % len(families)]
        n = int(rng.integers(n_range[0], n_range[1] + 1))
        graphs.append(make_graph(fam, n, rng))
        fams.append(fam)
    return GraphSet(name, graphs, fams)


def build_all_sets(cfg: dict) -> dict[str, GraphSet]:
    d = cfg["data"]
    sets = {
        "val": build_set("val", TRAIN_FAMILIES, d["train_n"], d["n_val"], 1_000_001),
        "test_id": build_set("test_id", TRAIN_FAMILIES, d["train_n"], d["n_test"], 2_000_002),
        "test_n100": build_set("test_n100", TRAIN_FAMILIES, [100, 100], d["n_test_large"], 3_000_003),
        "test_n200": build_set("test_n200", TRAIN_FAMILIES, [200, 200], d["n_test_large"] // 2, 4_000_004),
        "test_unseen": build_set("test_unseen", UNSEEN_FAMILIES, d["train_n"], d["n_test"] // 2, 5_000_005),
    }
    rg = real_graphs()
    sets["test_real"] = GraphSet("test_real", list(rg.values()), list(rg.keys()))
    return sets


def save_sets(sets, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(sets, f)


def load_sets(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def bfs_order(G: nx.Graph) -> list[int]:
    """BFS from a pseudo-peripheral node (farthest node from node 0)."""
    dist = nx.single_source_shortest_path_length(G, 0)
    start = max(dist, key=lambda v: (dist[v], -v))
    order = list(nx.bfs_tree(G, start).nodes())
    return order


def node_order(G: nx.Graph, mode: str, rng: np.random.Generator | None = None) -> list[int]:
    if mode == "bfs":
        return bfs_order(G)
    if mode == "random":
        rng = rng or np.random.default_rng(0)
        return list(rng.permutation(G.number_of_nodes()))
    raise ValueError(mode)


class TrainSampler:
    """Infinite stream of training batches: B graphs that share one size n."""

    def __init__(self, cfg: dict, seed: int):
        self.rng = np.random.default_rng(10_000 + seed)
        self.n_range = cfg["data"]["train_n"]

    def sample(self, B: int):
        n = int(self.rng.integers(self.n_range[0], self.n_range[1] + 1))
        return [make_graph(TRAIN_FAMILIES[i % len(TRAIN_FAMILIES)], n, self.rng) for i in range(B)]

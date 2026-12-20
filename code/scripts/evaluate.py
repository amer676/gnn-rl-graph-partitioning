"""Evaluate every method on every test set (parallel over method x seed).

Outputs (in results/):
  eval_per_graph.csv   one row per (set, method, seed, graph)
  runtime.csv          wall-clock inference time per graph (batch size 1, 1 thread)
  summary.csv          mean +- std over seeds of the per-seed average metrics
  stats.txt / stats.csv  paired Wilcoxon tests: GNN-PPO vs every other method
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor

from common import Paths, limit_threads, load_cfg, variant_spec

limit_threads(1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEST_SETS = ["test_id", "test_n100", "test_n200", "test_unseen", "test_real"]
CLASSICAL = ["random", "greedy", "spectral", "kernighan_lin"]
DETERMINISTIC = {"greedy", "spectral", "greedy+kl", "spectral+kl"}
REFINED = ["greedy+kl", "spectral+kl", "gnn_ppo+kl"]  # method output refined by Kernighan-Lin


def _solver(cfg, P, method, seed):
    import torch

    from gpart import baselines as bl
    from gpart.gap import GAPNet, gap_partition
    from gpart.ppo import make_policy, run_policy

    torch.set_num_threads(1)
    k = cfg["k"]
    if method.endswith("+kl"):
        base = _solver(cfg, P, method[:-3], seed)
        return lambda gs: [bl.kl_refine(G, a, seed * 1000 + i) for i, (G, a) in enumerate(zip(gs, base(gs)))]
    if method == "random":
        rng = np.random.default_rng(seed)
        return lambda gs: [bl.random_balanced(G, k, rng) for G in gs]
    if method == "greedy":
        return lambda gs: [bl.greedy(G, k) for G in gs]
    if method == "spectral":
        return lambda gs: [bl.spectral_bisection(G) for G in gs]
    if method == "kernighan_lin":
        return lambda gs: [bl.kernighan_lin(G, seed * 1000 + i) for i, G in enumerate(gs)]
    if method == "gap":
        net = GAPNet(k, cfg["model"]["hidden"], cfg["model"]["layers"])
        net.load_state_dict(torch.load(P.ckpt / f"gap_s{seed}.pt"))
        net.eval()
        return lambda gs: [gap_partition(net, G, k, seed * 1000 + i) for i, G in enumerate(gs)]
    v = variant_spec(cfg, method)
    pol = make_policy(cfg, v)
    pol.load_state_dict(torch.load(P.ckpt / f"{method}_s{seed}.pt"))
    pol.eval()
    return lambda gs: run_policy(pol, gs, cfg, v, greedy=True, seed=seed)


def _job(args):
    cfg_path, method, seed, do_timing, timing_graphs = args
    from gpart.graphs import load_sets
    from gpart.metrics import evaluate_assignment

    cfg = load_cfg(cfg_path)
    P = Paths(cfg)
    sets = load_sets(P.data)
    k = cfg["k"]
    f = _solver(cfg, P, method, seed)
    rows, trows = [], []
    for sname in TEST_SETS:
        gs = sets[sname]
        for i, (G, a) in enumerate(zip(gs.graphs, f(gs.graphs))):
            rows.append({"set": sname, "method": method, "seed": seed, "graph": i,
                         "family": gs.families[i], "n": G.number_of_nodes(),
                         "m": G.number_of_edges(), **evaluate_assignment(G, a, k)})
        if do_timing:
            sub = gs.graphs[:timing_graphs]
            t0 = time.perf_counter()
            for G in sub:
                f([G])
            trows.append({"set": sname, "method": method,
                          "mean_n": float(np.mean([G.number_of_nodes() for G in sub])),
                          "ms_per_graph": (time.perf_counter() - t0) / len(sub) * 1000})
    print(f"evaluated {method} seed {seed}", flush=True)
    return rows, trows


def main():
    from scipy.stats import wilcoxon

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--timing_graphs", type=int, default=10)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    P = Paths(cfg)
    learned = [m for m in ["gap"] + list(cfg["variants"]) if (P.ckpt / f"{m}_s0.pt").exists()]
    methods = CLASSICAL + learned + [m for m in REFINED if m != "gnn_ppo+kl" or "gnn_ppo" in learned]
    print("methods:", methods, flush=True)
    jobs = []
    for m in methods:
        seeds = [0] if m in DETERMINISTIC else cfg["seeds"]
        for i, s in enumerate(seeds):
            jobs.append((args.config, m, s, i == 0, args.timing_graphs))
    rows, trows = [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        for r, t in ex.map(_job, jobs):
            rows += r
            trows += t

    df = pd.DataFrame(rows)
    df.to_csv(P.res / "eval_per_graph.csv", index=False)
    pd.DataFrame(trows).to_csv(P.res / "runtime.csv", index=False)
    per_seed = df.groupby(["set", "method", "seed"]).agg(
        cut_ratio=("cut_ratio", "mean"), imbalance=("imbalance", "mean"),
        feasible=("feasible", "mean"), cut=("cut", "mean")).reset_index()
    summ = per_seed.groupby(["set", "method"]).agg(
        cut_ratio_mean=("cut_ratio", "mean"), cut_ratio_std=("cut_ratio", "std"),
        cut_mean=("cut", "mean"), imbalance_mean=("imbalance", "mean"),
        feasible_rate=("feasible", "mean"), n_seeds=("seed", "nunique")).reset_index()
    summ["cut_ratio_std"] = summ["cut_ratio_std"].fillna(0.0)
    summ.to_csv(P.res / "summary.csv", index=False)

    # paired statistics (per-graph values averaged over seeds)
    lines, srows = [], []
    g = df.groupby(["set", "method", "graph"])["cut_ratio"].mean().reset_index()
    for sname in ["test_id", "test_n100", "test_n200", "test_unseen"]:
        piv = g[g.set == sname].pivot(index="graph", columns="method", values="cut_ratio")
        if "gnn_ppo" not in piv:
            continue
        for other in piv.columns:
            if other == "gnn_ppo":
                continue
            d = piv["gnn_ppo"] - piv[other]
            win, tie, loss = (d < -1e-12).mean(), (d.abs() <= 1e-12).mean(), (d > 1e-12).mean()
            try:
                p = float(wilcoxon(piv["gnn_ppo"], piv[other]).pvalue)
            except ValueError:
                p = float("nan")
            srows.append({"set": sname, "other": other, "mean_diff": float(d.mean()),
                          "win": win, "tie": tie, "loss": loss, "p_value": p})
            lines.append(f"{sname:12s} gnn_ppo vs {other:17s} mean diff {d.mean():+.4f}  "
                         f"win/tie/loss {win:.2f}/{tie:.2f}/{loss:.2f}  wilcoxon p={p:.2e}")
    (P.res / "stats.txt").write_text("\n".join(lines) + "\n")
    pd.DataFrame(srows).to_csv(P.res / "stats.csv", index=False)
    print("\n".join(lines))
    print(summ.to_string())


if __name__ == "__main__":
    main()

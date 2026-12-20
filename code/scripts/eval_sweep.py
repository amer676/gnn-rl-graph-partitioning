"""Multi-objective sensitivity analysis: evaluate the soft-constraint GNN-PPO
policies (imbalance penalty weight lambda, no hard cap) on the in-distribution
test set. Writes results/sweep.csv (one row per lambda x seed)."""
import argparse

from common import Paths, limit_threads, load_cfg, variant_spec

limit_threads(2)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from gpart import baselines as bl  # noqa: E402
from gpart.graphs import load_sets  # noqa: E402
from gpart.metrics import evaluate_assignment  # noqa: E402
from gpart.ppo import make_policy, run_policy  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
args = ap.parse_args()
torch.set_num_threads(2)
cfg = load_cfg(args.config)
P = Paths(cfg)
k = cfg["k"]
test = load_sets(P.data)["test_id"].graphs


def summarize(method, lam, seed, assigns):
    m = [evaluate_assignment(G, a, k) for G, a in zip(test, assigns)]
    return {"method": method, "lambda": lam, "seed": seed,
            "cut_ratio": float(np.mean([r["cut_ratio"] for r in m])),
            "imbalance": float(np.mean([r["imbalance"] for r in m])),
            "feasible": float(np.mean([r["feasible"] for r in m]))}


rows = []
for lam in cfg["sweep_lambdas"]:
    name = f"soft_l{lam}"
    for seed in cfg["sweep_seeds"]:
        p = P.ckpt / f"{name}_s{seed}.pt"
        if not p.exists():
            print("missing", p)
            continue
        v = variant_spec(cfg, name)
        pol = make_policy(cfg, v)
        pol.load_state_dict(torch.load(p))
        pol.eval()
        rows.append(summarize("gnn_ppo_soft", lam, seed, run_policy(pol, test, cfg, v, seed=seed)))
        print(rows[-1], flush=True)
# reference points: hard-constrained methods (imbalance ~ 0)
rows.append(summarize("greedy", np.nan, 0, [bl.greedy(G, k) for G in test]))
rows.append(summarize("spectral", np.nan, 0, [bl.spectral_bisection(G) for G in test]))
df = pd.DataFrame(rows)
df.to_csv(P.res / "sweep.csv", index=False)
print(df.groupby(["method", "lambda"], dropna=False).mean(numeric_only=True))

"""Train learned methods.

  python scripts/train.py --variant gnn_ppo              # all seeds from config
  python scripts/train.py --variant mlp_ppo --seeds 0 1
  python scripts/train.py --variant gap                  # GNN non-RL baseline
  python scripts/train.py --variant soft_l0.1            # multi-objective sweep point
"""
import argparse
import platform

from common import Paths, limit_threads, load_cfg, save_json, variant_spec

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True)
ap.add_argument("--seeds", type=int, nargs="*")
ap.add_argument("--config", default=None)
ap.add_argument("--threads", type=int, default=2)
args = ap.parse_args()
limit_threads(args.threads)

import torch  # noqa: E402  (after thread limits)

from gpart.graphs import load_sets  # noqa: E402

torch.set_num_threads(args.threads)
cfg = load_cfg(args.config)
P = Paths(cfg)
sets = load_sets(P.data)
val = sets["val"].graphs
default_seeds = cfg["sweep_seeds"] if args.variant.startswith("soft_l") else cfg["seeds"]
seeds = args.seeds if args.seeds is not None else default_seeds

for seed in seeds:
    if args.variant == "gap":
        from gpart.gap import train_gap
        model, hist, secs = train_gap(cfg, seed, val)
    else:
        from gpart.ppo import train_ppo
        model, hist, secs = train_ppo(cfg, variant_spec(cfg, args.variant), seed, val)
    torch.save(model.state_dict(), P.ckpt / f"{args.variant}_s{seed}.pt")
    save_json({"variant": args.variant, "seed": seed, "train_seconds": secs, "history": hist,
               "torch": torch.__version__, "python": platform.python_version(),
               "machine": platform.machine(), "processor": platform.processor(),
               "system": platform.platform(), "threads": args.threads,
               "n_params": int(sum(p.numel() for p in model.parameters()))},
              P.hist / f"{args.variant}_s{seed}.json")
    print(f"done {args.variant} seed {seed} in {secs:.0f}s", flush=True)

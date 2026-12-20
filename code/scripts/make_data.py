"""Generate the fixed validation/test graph sets (training graphs are sampled on the fly)."""
import argparse

from common import Paths, load_cfg

from gpart.graphs import build_all_sets, save_sets

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
args = ap.parse_args()
cfg = load_cfg(args.config)
P = Paths(cfg)
sets = build_all_sets(cfg)
save_sets(sets, P.data)
for name, s in sets.items():
    ns = [G.number_of_nodes() for G in s.graphs]
    ms = [G.number_of_edges() for G in s.graphs]
    print(f"{name:12s} graphs={len(s.graphs):4d} n=[{min(ns)},{max(ns)}] "
          f"mean_m={sum(ms) / len(ms):.1f} families={sorted(set(s.families))}")
print("saved", P.data)

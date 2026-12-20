"""Load experiment outputs and phrase them. Every number in the report, slides
and discussion guide comes through this module, straight from results/*.csv."""
import glob
import json

import numpy as np
import pandas as pd

from common import Paths, load_cfg

LABEL = {"random": "Random", "greedy": "Greedy (BFS)", "spectral": "Spectral bisection",
         "kernighan_lin": "Kernighan–Lin (random init)", "gap": "GNN unsupervised (GAP-style)",
         "mlp_ppo": "MLP + PPO", "gnn_ppo": "GNN + PPO (proposed)",
         "abl_gnn_1layer": "Ablation: 1 GNN layer", "abl_random_order": "Ablation: random node order",
         "abl_no_nbr_feats": "Ablation: no neighbour-part features",
         "greedy+kl": "Greedy + KL refinement", "spectral+kl": "Spectral + KL refinement",
         "gnn_ppo+kl": "GNN + PPO + KL refinement"}
SHORT = {"random": "Random", "greedy": "Greedy", "spectral": "Spectral", "kernighan_lin": "KL",
         "gap": "GAP-style GNN", "mlp_ppo": "MLP+PPO", "gnn_ppo": "GNN+PPO",
         "abl_gnn_1layer": "1-layer GNN", "abl_random_order": "Random order",
         "abl_no_nbr_feats": "No nbr. feats", "greedy+kl": "Greedy+KL", "spectral+kl": "Spectral+KL",
         "gnn_ppo+kl": "GNN+PPO+KL"}
SETS = {"test_id": "In-distribution (n = 20–50)", "test_n100": "Larger graphs (n = 100)",
        "test_n200": "Larger graphs (n = 200)", "test_unseen": "Unseen families (grid, PLC)",
        "test_real": "Real graphs (4)"}
FAMILY = {"sbm": "Stochastic block model", "rgg": "Random geometric", "ws": "Watts–Strogatz",
          "ba": "Barabási–Albert", "grid": "2-D grid", "plc": "Power-law cluster",
          "karate": "Karate club", "les_miserables": "Les Misérables", "florentine": "Florentine families",
          "davis_women": "Davis Southern Women"}


class Results:
    def __init__(self, config=None):
        self.cfg = load_cfg(config)
        self.P = Paths(self.cfg)
        r = self.P.res
        self.summ = pd.read_csv(r / "summary.csv")
        self.per_graph = pd.read_csv(r / "eval_per_graph.csv")
        self.runtime = pd.read_csv(r / "runtime.csv")
        self.stats = pd.read_csv(r / "stats.csv") if (r / "stats.csv").exists() else pd.DataFrame()
        self.sweep = pd.read_csv(r / "sweep.csv") if (r / "sweep.csv").exists() else pd.DataFrame()
        self.hist = {}
        for p in sorted(glob.glob(str(self.P.hist / "*.json"))):
            h = json.load(open(p))
            self.hist.setdefault(h["variant"], []).append(h)
        self.methods = set(self.summ.method)

    # ------------------------------------------------------------------ numbers
    def cr(self, method, s="test_id"):
        row = self.summ[(self.summ.method == method) & (self.summ.set == s)]
        if row.empty:
            return float("nan"), float("nan")
        return float(row.cut_ratio_mean.iloc[0]), float(row.cut_ratio_std.iloc[0])

    def f(self, method, s="test_id", std=True):
        m, sd = self.cr(method, s)
        if np.isnan(m):
            return "n/a"
        return f"{m:.3f} ± {sd:.3f}" if std and sd > 0 else f"{m:.3f}"

    def feasible(self, method, s="test_id"):
        row = self.summ[(self.summ.method == method) & (self.summ.set == s)]
        return float(row.feasible_rate.iloc[0]) if len(row) else float("nan")

    def rel(self, a, b, s="test_id"):
        """Relative change of a vs b in % (negative = a has lower cut = better)."""
        return (self.cr(a, s)[0] - self.cr(b, s)[0]) / self.cr(b, s)[0] * 100

    def stat(self, other, s="test_id"):
        if self.stats.empty:
            return None
        r = self.stats[(self.stats.set == s) & (self.stats.other == other)]
        return r.iloc[0].to_dict() if len(r) else None

    def ranking(self, s="test_id", methods=None):
        d = self.summ[self.summ.set == s]
        if methods is not None:
            d = d[d.method.isin(methods)]
        return list(d.sort_values("cut_ratio_mean").method)

    def train_minutes(self, variant):
        h = self.hist.get(variant, [])
        return float(np.mean([x["train_seconds"] for x in h]) / 60) if h else float("nan")

    def n_params(self, variant):
        h = self.hist.get(variant, [])
        return h[0].get("n_params") if h else None

    def env_info(self):
        import os
        info = {}
        for hs in self.hist.values():
            h = hs[0]
            info = {k: h.get(k) for k in ("torch", "python", "machine", "processor", "system", "threads")}
            break
        try:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
            info["cores"] = len(os.sched_getaffinity(0))
            q = open("/sys/fs/cgroup/cpu.max").read().split()
            if q[0] != "max":
                info["cores"] = int(int(q[0]) / int(q[1]))
        except (OSError, AttributeError, ValueError):
            pass
        return info

    def ms(self, method, s):
        r = self.runtime[(self.runtime.method == method) & (self.runtime.set == s)]
        return float(r.ms_per_graph.iloc[0]) if len(r) else float("nan")

    def family_table(self, methods, s="test_id"):
        d = self.per_graph[(self.per_graph.set == s) & self.per_graph.method.isin(methods)]
        t = d.groupby(["family", "method"]).cut_ratio.mean().unstack()
        return t[[m for m in methods if m in t.columns]]

    def real_table(self, methods):
        d = self.per_graph[(self.per_graph.set == "test_real") & self.per_graph.method.isin(methods)]
        g = d.groupby(["family", "method"]).cut
        return g.mean().unstack()[[m for m in methods if m in set(d.method)]], g.std().unstack()

    def sweep_table(self):
        if self.sweep.empty:
            return pd.DataFrame()
        s = self.sweep[self.sweep.method == "gnn_ppo_soft"]
        return s.groupby("lambda").agg(cut=("cut_ratio", "mean"), cut_sd=("cut_ratio", "std"),
                                       imb=("imbalance", "mean"), imb_sd=("imbalance", "std"),
                                       feas=("feasible", "mean")).reset_index()

    def per_seed(self, method, s="test_id"):
        d = self.per_graph[(self.per_graph.set == s) & (self.per_graph.method == method)]
        return d.groupby("seed").cut_ratio.mean()

    def escape(self, method, s="test_id", tol=0.005):
        """Seeds whose policy differs from the greedy-equivalent solution.
        Returns (n_escaped, n_seeds, mean cut of escaped seeds)."""
        ps, g = self.per_seed(method, s), self.cr("greedy", s)[0]
        esc = ps[(ps - g).abs() > tol]
        return len(esc), len(ps), (float(esc.mean()) if len(esc) else float("nan"))

    def val_selected(self, method, s="test_id"):
        """Test cut of the seed with the best validation score (legitimate model selection)."""
        h = self.hist.get(method, [])
        if not h:
            return None, float("nan")
        best = min(h, key=lambda x: min(e["val_cut_ratio"] for e in x["history"]))
        return best["seed"], float(self.per_seed(method, s).get(best["seed"], float("nan")))

    # ------------------------------------------------------------------ phrasing
    def compare(self, a, b, s="test_id"):
        """Plain-English comparison of a vs b on set s, with the paired test."""
        ma, mb = self.cr(a, s)[0], self.cr(b, s)[0]
        if np.isnan(ma) or np.isnan(mb):
            return f"{SHORT.get(a, a)} vs {SHORT.get(b, b)}: not available"
        r = (ma - mb) / mb * 100
        word = "lower" if ma < mb else "higher"
        txt = f"{SHORT.get(a, a)} reaches {ma:.3f} vs {mb:.3f} for {SHORT.get(b, b)} ({abs(r):.1f}% {word} cut)"
        st = self.stat(b, s) if a == "gnn_ppo" else None
        if st is not None and not np.isnan(st["p_value"]):
            sig = "significant" if st["p_value"] < 0.05 else "not significant"
            txt += (f"; per-graph wins/ties/losses {st['win']:.0%}/{st['tie']:.0%}/{st['loss']:.0%}, "
                    f"Wilcoxon p = {st['p_value']:.1e} ({sig} at 0.05)")
        return txt

    def better(self, a, b, s="test_id"):
        return self.cr(a, s)[0] < self.cr(b, s)[0]

    def significant(self, other, s="test_id"):
        st = self.stat(other, s)
        return st is not None and st["p_value"] < 0.05

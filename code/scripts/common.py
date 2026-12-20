import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_cfg(path=None):
    with open(path or ROOT / "configs" / "default.yaml") as f:
        return yaml.safe_load(f)


class Paths:
    """All output locations derive from cfg['out'] (results/ or results_smoke/)."""

    def __init__(self, cfg):
        self.res = ROOT / cfg.get("out", "results")
        self.data = ROOT / "data" / f"graph_sets_{cfg.get('out', 'results')}.pkl"
        self.ckpt = self.res / "checkpoints"
        self.hist = self.res / "histories"
        self.fig = self.res / "figures"
        self.deliv = self.res / "deliverables"
        for d in (self.res, self.ckpt, self.hist, self.fig, self.deliv, self.data.parent):
            d.mkdir(parents=True, exist_ok=True)


def variant_spec(cfg, name):
    if name.startswith("soft_l"):
        return {"name": name, "policy": "gnn", "soft_lambda": float(name[len("soft_l"):])}
    v = dict(cfg["variants"][name])
    v["name"] = name
    return v


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def limit_threads(n):
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[k] = str(n)

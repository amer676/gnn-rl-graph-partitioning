"""PPO with action masking for the batched partitioning environment."""
from __future__ import annotations

import copy
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from .env import PartitionEnv, num_features
from .graphs import TrainSampler
from .metrics import evaluate_assignment
from .models import build_policy


def make_policy(cfg, variant):
    k = cfg["k"]
    in_dim = num_features(k, variant.get("nbr_feats", True))
    return build_policy(variant["policy"], in_dim, k, cfg["model"]["hidden"],
                        variant.get("layers", cfg["model"]["layers"]))


@torch.no_grad()
def run_policy(policy, graphs, cfg, variant, greedy=True, seed=0):
    """Partition every graph (grouped by size so they can be batched).
    Returns a list of assignment arrays aligned with `graphs`."""
    groups = defaultdict(list)
    for i, G in enumerate(graphs):
        groups[G.number_of_nodes()].append(i)
    out = [None] * len(graphs)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    for _, idx in groups.items():
        for s in range(0, len(idx), 64):
            chunk = idx[s:s + 64]
            env = make_env([graphs[i] for i in chunk], cfg, variant, rng)
            obs = env.reset()
            done = False
            while not done:
                x, cur, mask = obs
                logits, _ = policy(x, env.adj, cur, mask)
                a = logits.argmax(-1) if greedy else torch.multinomial(
                    F.softmax(logits, -1), 1, generator=gen).squeeze(-1)
                obs, _, done = env.step(a)
            for j, i in enumerate(chunk):
                out[i] = env.assign[j].numpy().copy()
    return out


def make_env(graphs, cfg, variant, rng):
    return PartitionEnv(graphs, k=cfg["k"], eps=cfg["eps"], order=variant.get("order", "bfs"),
                        soft_lambda=variant.get("soft_lambda"),
                        use_nbr_feats=variant.get("nbr_feats", True), rng=rng)


def mean_val_cut(policy, val_graphs, cfg, variant):
    policy.eval()
    assigns = run_policy(policy, val_graphs, cfg, variant)
    policy.train()
    m = [evaluate_assignment(G, a, cfg["k"]) for G, a in zip(val_graphs, assigns)]
    return float(np.mean([r["cut_ratio"] for r in m])), float(np.mean([r["imbalance"] for r in m]))


def _log(s):
    print(s, flush=True)


def train_ppo(cfg, variant, seed, val_graphs, log=_log):
    torch.manual_seed(seed)
    np.random.seed(seed)
    p = cfg["ppo"]
    policy = make_policy(cfg, variant)
    opt = torch.optim.Adam(policy.parameters(), lr=p["lr"])
    sampler = TrainSampler(cfg, seed)
    rng = np.random.default_rng(seed)
    soft = variant.get("soft_lambda") is not None
    # model selection: lowest val cut (hard) or lowest val penalised return (soft)
    best, best_state, hist = 1e9, None, []
    t0 = time.time()
    for upd in range(1, p["updates"] + 1):
        env = make_env(sampler.sample(p["batch_graphs"]), cfg, variant, rng)
        obs = env.reset()
        X, CUR, MASK, ACT, LOGP, VAL, REW = [], [], [], [], [], [], []
        done = False
        with torch.no_grad():
            while not done:
                x, cur, mask = obs
                logits, v = policy(x, env.adj, cur, mask)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                X.append(x); CUR.append(cur); MASK.append(mask); ACT.append(a)
                LOGP.append(dist.log_prob(a)); VAL.append(v)
                obs, r, done = env.step(a)
                REW.append(r)
        T, B = len(REW), env.B
        rew, val = torch.stack(REW), torch.stack(VAL)  # [T,B]
        adv = torch.zeros_like(rew)
        last = torch.zeros(B)
        for t in reversed(range(T)):  # GAE, gamma = 1, terminal value 0
            nv = val[t + 1] if t + 1 < T else torch.zeros(B)
            delta = rew[t] + p["gamma"] * nv - val[t]
            last = delta + p["gamma"] * p["gae_lambda"] * last
            adv[t] = last
        ret = adv + val
        # flatten (t,b)
        X = torch.stack(X).reshape(T * B, env.n, -1)
        CUR, MASK = torch.stack(CUR).reshape(-1), torch.stack(MASK).reshape(T * B, -1)
        ACT, LOGP = torch.stack(ACT).reshape(-1), torch.stack(LOGP).reshape(-1)
        ADV, RET = adv.reshape(-1), ret.reshape(-1)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        bidx = torch.arange(B).repeat(T)
        N = T * B
        for _ in range(p["epochs"]):
            perm = torch.randperm(N)
            for s in range(0, N, p["minibatch"]):
                mb = perm[s:s + p["minibatch"]]
                logits, v = policy(X[mb], env.adj[bidx[mb]], CUR[mb], MASK[mb])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(ACT[mb]) - LOGP[mb])
                s1 = ratio * ADV[mb]
                s2 = torch.clamp(ratio, 1 - p["clip"], 1 + p["clip"]) * ADV[mb]
                loss = (-torch.min(s1, s2).mean() + p["vf_coef"] * F.mse_loss(v, RET[mb])
                        - p["ent_coef"] * dist.entropy().mean())
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), p["max_grad_norm"])
                opt.step()
        train_cut = float((env.cut / env.E).mean())
        if upd % p["eval_every"] == 0 or upd == p["updates"]:
            vc, vi = mean_val_cut(policy, val_graphs, cfg, variant)
            score = vc + (variant["soft_lambda"] * vi if soft else 0.0)
            hist.append({"update": upd, "train_cut_ratio": train_cut, "val_cut_ratio": vc,
                         "val_imbalance": vi, "time": time.time() - t0})
            if score < best:
                best, best_state = score, copy.deepcopy(policy.state_dict())
            log(f"[{variant['name']} s{seed}] upd {upd} train_cut {train_cut:.4f} "
                f"val_cut {vc:.4f} val_imb {vi:.3f} ({time.time() - t0:.0f}s)")
    policy.load_state_dict(best_state)
    return policy, hist, time.time() - t0

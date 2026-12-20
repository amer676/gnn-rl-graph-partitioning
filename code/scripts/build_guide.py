"""Build the oral-defence discussion guide (.docx) from results/*.csv.
Conceptual answers are fixed text; every number comes from the results."""
import argparse

import numpy as np

from docx_helpers import add_page_number_footer, bullets, new_document, para, table
from results_lib import LABEL, SETS, SHORT, Results

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
args = ap.parse_args()
R = Results(args.config)
cfg = R.cfg
has = lambda m: m in R.methods  # noqa: E731
better_g = R.better("gnn_ppo", "greedy")
better_m = R.better("gnn_ppo", "mlp_ppo")
better_gap = R.better("gnn_ppo", "gap")
beats_classical = R.better("gnn_ppo", "spectral") and R.better("gnn_ppo", "kernighan_lin")

doc = new_document()
add_page_number_footer(doc)
p = para(doc, "Discussion Guide — Oral Defence", size=22)
p.runs[0].bold = True
para(doc, "Project 3: Balanced Graph Partitioning with GNN + Reinforcement Learning", size=13)
para(doc, "Amer Abdelhamid — ID 320230079", size=12)
para(doc, "How to use this guide: read Sections 1–3 the day before; rehearse Section 4 with the slides open; "
          "have a teammate quiz you with Sections 5–6. Every number below was generated from your own results "
          "files (results/summary.csv, stats.csv, sweep.csv), so it matches the report and slides.", italic=True)


def qa(q, a):
    p = para(doc, q, space_after=2)
    p.runs[0].bold = True
    para(doc, a, align="justify")


# ------------------------------------------------------------------ 1 pitch
doc.add_heading("1. Your pitch", 1)
doc.add_heading("30-second version", 2)
para(doc, f"“We split graphs into two equal halves while cutting as few edges as possible — a classic NP-hard "
          f"problem behind load balancing in parallel computing. We framed it as a sequential decision problem: "
          f"an agent visits the nodes one by one and puts each in a part, and a mask stops it from ever "
          f"overfilling a part. A GraphSAGE network reads the graph and PPO trains it. On held-out graphs it "
          f"cuts {R.cr('gnn_ppo')[0]:.1%} of the edges, versus {R.cr('greedy')[0]:.1%} for a greedy rule and "
          f"{R.cr('spectral')[0]:.1%} for spectral bisection, and we tested larger graphs, new graph types and "
          f"real networks.”", italic=True)
doc.add_heading("2-minute version (structure)", 2)
bullets(doc, [
    ("Problem (20 s):", "balanced 2-way partitioning; objective = edge-cut ratio; hard constraint = at most ⌈n/2⌉ nodes per part."),
    ("Formulation (30 s):", "MDP — state = graph + partial assignment; action = part for current node; mask enforces balance; "
                            "reward = −new cut edges · n/|E|, so the return is exactly −n · cut ratio."),
    ("Method (20 s):", "3-layer GraphSAGE encoder, actor-critic heads, PPO with GAE, best checkpoint on validation."),
    ("Evidence (40 s):", f"{len(cfg['seeds'])} seeds; baselines that each remove one ingredient (greedy, MLP+PPO, "
                         f"GAP-style GNN) plus spectral and Kernighan–Lin; Wilcoxon tests; ablations; generalization; λ sweep."),
    ("Take-away (10 s):", ("the learned policy beats the non-learned and partially-learned baselines but classical "
                           "methods remain strong; the best use is as an initialiser for local search."
                           if (better_g and not beats_classical) else
                           "summarise the ranking in Section 2 honestly — including where the policy loses.")),
])

# ------------------------------------------------------------------ 2 numbers
doc.add_heading("2. Numbers to know by heart", 1)
rows = []
for m in [x for x in ["random", "greedy", "spectral", "kernighan_lin", "gap", "mlp_ppo", "gnn_ppo", "gnn_ppo+kl"] if has(x)]:
    rows.append([LABEL[m], R.f(m), R.f(m, "test_n200", std=False), R.f(m, "test_unseen", std=False)])
table(doc, ["Method", "In-dist. cut ratio", "n = 200", "Unseen families"], rows, widths_cm=[6.2, 3.4, 2.6, 3.0],
      align_right_from=1)
key = [
    f"GNN + PPO vs Greedy: {R.rel('gnn_ppo', 'greedy'):+.1f}% cut (negative = better).",
    f"GNN + PPO vs MLP + PPO: {R.rel('gnn_ppo', 'mlp_ppo'):+.1f}%.",
    f"GNN + PPO vs GAP-style GNN: {R.rel('gnn_ppo', 'gap'):+.1f}%.",
    f"GNN + PPO vs Spectral: {R.rel('gnn_ppo', 'spectral'):+.1f}%; vs Kernighan–Lin: {R.rel('gnn_ppo', 'kernighan_lin'):+.1f}%.",
    f"Training time: about {R.train_minutes('gnn_ppo'):.1f} min per seed on CPU; model size "
    f"{R.n_params('gnn_ppo') or 0:,} parameters.",
    f"Inference: {R.ms('gnn_ppo', 'test_id'):.1f} ms per graph (n ≤ 50) and {R.ms('gnn_ppo', 'test_n200'):.0f} ms at n = 200, "
    f"vs {R.ms('spectral', 'test_n200'):.0f} ms for spectral.",
    f"Feasibility: {R.feasible('gnn_ppo'):.0%} of partitions satisfy the balance constraint (guaranteed by masking).",
]
_ne, _ns, _em = R.escape("gnn_ppo")
key.append(f"Per seed (test cut): " + ", ".join(f"s{k} {v:.3f}" for k, v in R.per_seed("gnn_ppo").items()) +
           f" — {_ne} of {_ns} seeds escape the greedy optimum (mean {_em:.3f}); spectral is {R.cr('spectral')[0]:.3f}.")
_vs, _vc = R.val_selected("gnn_ppo")
key.append(f"Validation-selected seed: seed {_vs}, test cut {_vc:.3f} (model selection without looking at test data).")
st = R.stat("greedy")
if st:
    key.append(f"Per-graph wins/ties/losses vs Greedy: {st['win']:.0%}/{st['tie']:.0%}/{st['loss']:.0%} "
               f"(Wilcoxon p = {st['p_value']:.1e}).")
bullets(doc, key)

# ------------------------------------------------------------------ 3 the story / concepts
doc.add_heading("3. Concepts you must be able to explain simply", 1)
for q, a in [
    ("Edge cut and balance", "The cut counts edges whose endpoints are in different parts. Balance means each part "
     "has at most ⌈n/2⌉ nodes. Without balance the trivial answer is ‘everything in one part’ with zero cut."),
    ("Why reinforcement learning?", "The objective is a non-differentiable function of many discrete choices made in "
     "sequence. RL optimises the expected final cut directly from rewards, without labelled ‘correct’ partitions, "
     "which are NP-hard to compute."),
    ("Why a GNN?", "It is permutation-equivariant (relabelling nodes does not change the decision), works on any graph "
     "size with the same weights, and lets the decision for one node depend on the structure around it."),
    ("GraphSAGE in one line", "Each layer updates a node from its own vector and the mean of its neighbours’ vectors; "
     "three layers let information travel three hops."),
    ("PPO in one line", "A policy-gradient method that improves the policy using advantage estimates while clipping the "
     "probability ratio to [0.8, 1.2] so each update stays close to the previous policy."),
    ("GAE", "Generalised advantage estimation blends one-step and long-horizon advantage estimates with λ = 0.95 to "
     "trade bias for variance."),
    ("Action masking", "Logits of full parts are set to −10⁹ before the softmax, so their probability is zero; the "
     "constraint can never be violated and no learning effort is wasted on infeasible actions."),
    ("Why the return equals the objective", "Every edge is counted exactly once, when its second endpoint is assigned. "
     "So Σ rewards = −(n/|E|)·cut = −n · cut ratio; maximising return is minimising cut."),
    ("Spectral bisection", "Compute the Fiedler vector (eigenvector of the 2nd-smallest Laplacian eigenvalue) and split "
     "nodes at its median; it uses global information about the whole graph at once."),
    ("Kernighan–Lin", "Start from a balanced split and repeatedly swap pairs of nodes between the parts when the swap "
     "reduces the cut; swapping preserves balance."),
]:
    qa(q, a)

# ------------------------------------------------------------------ 4 slide-by-slide
doc.add_heading("4. Slide-by-slide talking points (≈ 9 minutes)", 1)
table(doc, ["#", "Slide", "Time", "Say this"], [
    ["1", "Title", "0:20", "Names; one-sentence summary of the project."],
    ["2", "Problem", "0:50", "Objective, hard balance constraint, why it matters, NP-hard → heuristics."],
    ["3", "Research questions", "0:40", "Each baseline removes one ingredient — that is how we attribute gains."],
    ["4", "Data", "0:50", "Four training families, disjoint seeds for val/test, unseen families, four real graphs."],
    ["5", "Architecture", "1:00", "Shared GraphSAGE encoder → actor (masked) + critic; PPO; validation checkpoint."],
    ["6", "MDP", "1:00", "State/action/reward/transition; return = −n · cut ratio; masking guarantees feasibility."],
    ["7", "Setup", "0:40", f"{len(cfg['seeds'])} seeds, mean ± std, Wilcoxon, equal budgets, test never used for selection."],
    ["8", "Main result", "1:10", f"GNN+PPO {R.cr('gnn_ppo')[0]:.3f}; vs greedy {R.rel('gnn_ppo', 'greedy'):+.0f}%, "
                                 f"vs MLP {R.rel('gnn_ppo', 'mlp_ppo'):+.0f}%; classical methods for context."],
    ["9", "Ablation + generalization", "1:00", "Which component matters most; how performance holds up at n = 100/200."],
    ["10", "Trade-off + refinement", "0:50", "λ sweep shows the hidden trade-off; KL from the learned start."],
    ["11", "Conclusion", "0:40", "Honest summary; limitations; future work."],
    ["12", "Reproducibility", "0:20", "One command reproduces everything; offer the smoke-test demo."],
], widths_cm=[0.8, 3.6, 1.3, 9.5], font_size=9)

# ------------------------------------------------------------------ 5 likely questions
doc.add_heading("5. Likely examiner questions with model answers", 1)
doc.add_heading("5.1 Problem formulation and environment", 2)
qa("Q: Why visit nodes in BFS order rather than letting the agent choose the node?",
   "Fixing the order keeps the action space at k actions instead of n·k, which makes learning much easier and lets "
   "us compare directly with a greedy rule using the same order. BFS from a peripheral node keeps the assigned region "
   "connected, so most decisions have assigned neighbours to reason about. "
   + (f"The random-order ablation changes the cut by {R.rel('abl_random_order', 'gnn_ppo'):+.1f}%, which shows how much "
      "the order matters." if has("abl_random_order") else "") +
   " Letting the agent pick the node is listed as future work.")
qa("Q: Why a per-step reward instead of only a final reward?",
   "Both give the same total, because each cut edge is counted exactly once. The per-step version gives immediate "
   "feedback on each decision, which reduces variance and speeds up learning.")
qa("Q: Why γ = 1?",
   "The task has a fixed finite horizon of n steps and we care about the total cut, not early cuts more than late "
   "ones. Discounting would make the return differ from the objective.")
qa("Q: How do you handle infeasible actions?",
   "With action masking: when a part is full, its logit is set to −10⁹, so the policy can never choose it. "
   f"This is why feasibility is {R.feasible('gnn_ppo'):.0%}. The soft-penalty variant shows what happens without it.")
qa("Q: Is the environment a real simulator?",
   "It is a synthetic, deterministic simulator: the transition only records the assignment, and the reward is computed "
   "exactly from the graph. There is no trace data or approximation in the environment itself.")
qa("Q: What exactly is in the node features?",
   "Assignment one-hot, unassigned flag, current-node flag, normalised degree, the fraction of neighbours already in "
   "each part, plus global loads and progress broadcast to every node.")

doc.add_heading("5.2 Model and training", 2)
qa("Q: Why GraphSAGE and not GCN or GAT?",
   "GraphSAGE’s mean aggregator with a separate self-weight is inductive and transfers to unseen graphs and sizes, "
   "which we need because every episode is a new graph. GAT would add attention at extra cost; with a fixed training "
   "budget we preferred the simpler encoder. Trying GAT is a reasonable extension.")
qa("Q: Why did you write the GNN layer yourself instead of using PyTorch Geometric?",
   "The graphs have at most 200 nodes, so a dense adjacency matrix is simple and fast; the layer is mathematically the "
   "same as SAGEConv with mean aggregation. It also removed a heavy dependency.")
qa("Q: How did you pick the hyper-parameters?",
   "Standard PPO defaults (clip 0.2, GAE 0.95, lr 3e-4, entropy 0.01) from the PPO literature, fixed before running the "
   "test evaluation. All learned methods share the same budget. We did not tune per method — this is stated as a "
   "threat to validity.")
qa("Q: How do you choose the final model?",
   f"Every {cfg['ppo']['eval_every']} updates we run the greedy policy on 100 validation graphs and keep the "
   "checkpoint with the lowest mean cut. The test sets are never used for selection.")
qa("Q: Does training converge? Is it stable across seeds?",
   f"The training-curve figure shows mean ± std over seeds. The across-seed standard deviation of the final test cut "
   f"ratio is {R.cr('gnn_ppo')[1]:.3f} for GNN + PPO, compared with {R.cr('mlp_ppo')[1]:.3f} for MLP + PPO.")

doc.add_heading("5.3 Baselines and fairness", 2)
qa("Q: Why these baselines?",
   "Each one removes one ingredient: Greedy removes learning (same order, hand-written rule), MLP + PPO removes the "
   "GNN, the GAP-style network removes RL. Spectral and Kernighan–Lin are the standard classical references.")
qa("Q: Is the comparison with Kernighan–Lin fair? It refines solutions, your agent constructs them.",
   "It is a different class of algorithm, which is why we also report KL started from each method’s output. That "
   "compares like with like: construction + refinement versus construction + refinement."
   + (f" From the GNN + PPO start KL reaches {R.f('gnn_ppo+kl')}, vs {R.f('kernighan_lin')} from a random start."
      if has("gnn_ppo+kl") else ""))
qa("Q: Why not METIS?",
   "METIS is the industrial standard for large graphs. We kept the project dependency-free and focused on small graphs; "
   "adding METIS/KaHIP is the first item for a publication-grade comparison. We say this in the limitations.")
qa("Q: The MLP sees neighbour fractions — isn’t that already graph information?",
   "Yes — it sees hand-crafted 1-hop statistics, which makes it a strong RL baseline without a learned encoder. The "
   "difference between GNN + PPO and MLP + PPO measures what learned multi-hop message passing adds on top of that.")

doc.add_heading("5.4 Results and statistics", 2)
qa("Q: Summarise your main result in one sentence.",
   f"On held-out graphs GNN + PPO reaches a cut ratio of {R.f('gnn_ppo')}; " + R.compare("gnn_ppo", "greedy") + ".")
qa("Q: Is the improvement statistically significant?",
   "; ".join(R.compare("gnn_ppo", o) for o in ["greedy", "mlp_ppo", "gap"] if has(o)) +
   ". We use the paired Wilcoxon signed-rank test because the same graphs are used by all methods and the differences "
   "need not be normally distributed.")
qa("Q: Why report mean ± std over seeds and not the best run?",
   "RL results vary with the random seed; reporting only the best run overstates performance. The assignment also "
   "requires at least 5 seeds with mean and standard deviation.")
qa("Q: Your method is worse than spectral / KL. Why should anyone use it?" if not beats_classical else
   "Q: Your method beats spectral and KL — are you sure the comparison is fair?",
   ("Honest answer: on these graphs the classical methods are stronger, because they use global information "
    "(spectral) or many improvement passes (KL), while our agent makes one irrevocable pass. The value of the learned "
    "policy is (i) it clearly improves over the hand-written constructive rule with the same order, (ii) it is a good "
    "starting point for local search, and (iii) the framework extends to objectives and constraints where no classical "
    "heuristic exists. Negative results are reported as the assignment requires."
    if not beats_classical else
    "Same test graphs, library defaults for classical methods, equal budgets for learned methods, and test sets never "
    "used for tuning. The advantage may be distribution-specific; the generalization tables show where it holds."))
qa("Q: Why is the standard deviation across seeds so large?",
   f"Because training has two outcomes, not noise around one. In {_ns - _ne} of {_ns} seeds the policy converges to "
   f"exactly the greedy rule (cut {R.cr('greedy')[0]:.3f}) — joining the side with more assigned neighbours is "
   f"rewarded immediately, so it is a strong local optimum. The other {_ne} seed(s) escape it and reach {_em:.3f}"
   + (f", better than spectral ({R.cr('spectral')[0]:.3f})" if _em < R.cr('spectral')[0] else "") +
   ". Escaping needs the agent to accept short-term cut costs for a better final cut — a hard exploration problem. "
   "Fixes we would try: longer training, a larger entropy bonus, curriculum over graph size, or simply training more "
   "seeds and selecting on validation.")
qa("Q: Isn’t picking the best seed cheating?",
   f"Picking by validation score is legitimate model selection — the test set is never looked at. It selects seed "
   f"{_vs} with test cut {_vc:.3f}. But the main result we report is the mean over all seeds, as the assignment requires; "
   "the selected-seed number is only a deployment-style reference.")
qa("Q: What does the ablation tell you?",
   "; ".join(f"{LABEL[m]}: {R.rel(m, 'gnn_ppo'):+.1f}% cut vs the full model"
             for m in ["abl_gnn_1layer", "abl_random_order", "abl_no_nbr_feats", "mlp_ppo"] if has(m)) +
   ". Positive values mean the removed component was helping. Caveat: with a bimodal outcome, these means mostly "
   "reflect how many seeds escaped the greedy optimum (" +
   ", ".join(f"{SHORT[m]} {R.escape(m)[0]}/{R.escape(m)[1]}" for m in ["gnn_ppo", "abl_gnn_1layer", "abl_random_order", "abl_no_nbr_feats"] if has(m)) +
   "), so with five seeds the ablation ranking is not reliable — say so openly.")
qa("Q: Does it generalise to larger graphs?",
   f"Trained on n = 20–50 only. At n = 100 it reaches {R.f('gnn_ppo', 'test_n100', False)} and at n = 200 "
   f"{R.f('gnn_ppo', 'test_n200', False)}, compared with {R.f('greedy', 'test_n200', False)} for greedy and "
   f"{R.f('spectral', 'test_n200', False)} for spectral at n = 200. The weights are shared across nodes and the "
   "features are size-normalised, so the same network runs unchanged.")
qa("Q: What about unseen topologies and real graphs?",
   f"Unseen families (grids, power-law cluster): {R.f('gnn_ppo', 'test_unseen', False)} vs "
   f"{R.f('greedy', 'test_unseen', False)} greedy. Real graphs: {R.f('gnn_ppo', 'test_real', False)} vs "
   f"{R.f('greedy', 'test_real', False)} greedy — but there are only four real graphs, so this is anecdotal.")
st_tab = R.sweep_table()
if not st_tab.empty:
    lo, hi = st_tab.iloc[0], st_tab.iloc[-1]
    qa("Q: What does the λ sweep show?",
       f"With λ = {lo['lambda']:g} the agent cuts {lo.cut:.3f} of edges but is unbalanced (imbalance {lo.imb:.2f}); with "
       f"λ = {hi['lambda']:g} it is almost balanced (imbalance {hi.imb:.2f}) at cut {hi.cut:.3f}. A weighted sum hides "
       "this trade-off, which is why the assignment asks to report each objective separately, and why we use a hard "
       "mask for the main results.")
qa("Q: How expensive is it?",
   f"About {R.train_minutes('gnn_ppo'):.1f} CPU-minutes of training per seed. Inference needs n sequential forward "
   f"passes: {R.ms('gnn_ppo', 'test_id'):.1f} ms per graph for n ≤ 50, {R.ms('gnn_ppo', 'test_n200'):.0f} ms at n = 200. "
   "Greedy is faster; dense O(n²) message passing limits scale.")

doc.add_heading("5.5 Novelty, integrity and reproducibility", 2)
qa("Q: What is novel in your work?",
   "We do not claim a new algorithm — GraphSAGE + PPO is a standard combination, and the assignment explicitly says "
   "not to present it as novel. What we contribute is a controlled evaluation: a masked MDP whose return equals the "
   "objective exactly, baselines that isolate each ingredient, ablations, generalization tests, the hard-mask versus "
   "soft-penalty comparison, and the learned-initialiser + local-search hybrid.")
qa("Q: Could your test results be leaked into training?",
   "No: training graphs come from a generator seeded in one range, validation and test sets from fixed, disjoint seeds "
   "saved once to disk; test graphs are never used for training, selection or tuning.")
qa("Q: Can I reproduce your results?",
   "Yes: run ./run_all.sh. It regenerates the data, trains every method and seed, evaluates, draws the figures and "
   "rebuilds the report and slides. A smoke-test config runs the whole pipeline in minutes.")
qa("Q: Did you use AI tools?",
   "Answer truthfully and consistently with the statement in the README and report appendix (edit that statement to "
   "reflect your own contribution before submitting).")

# ------------------------------------------------------------------ 6 curveballs
doc.add_heading("6. Harder or curveball questions", 1)
for q, a in [
    ("Q: Your problem is solvable exactly for n = 30 — why not compare with the optimum?",
     "Good point: for small graphs an integer program could give the exact optimum and an optimality gap. We did not "
     "include it to keep the project dependency-free; it is a natural addition and would quantify how far every method "
     "is from optimal."),
    ("Q: What happens with k = 4?",
     "The environment, masking and policy already support any k (k logits, k load features). Spectral and KL would need "
     "recursive bisection. We only ran k = 2."),
    ("Q: Why is your reward scaled by n/|E|?",
     "So that the return equals −n · cut ratio, which keeps reward magnitudes comparable across graphs of different "
     "density; advantages are additionally normalised per batch."),
    ("Q: Couldn’t greedy just be improved by a better tie-breaking rule?",
     "Possibly; greedy is meant as the simplest rule with the same information and order. The ablations and the MLP "
     "baseline are the stronger controls."),
    ("Q: Why might the policy fail on Barabási–Albert graphs?",
     "Hub nodes connect to many parts of the graph; once the hub is placed, many later cuts are forced. A single pass "
     "cannot undo an early bad decision — local search can. Point to the per-family table."),
    ("Q: Why no GPU?",
     "The graphs are tiny and the rollouts are sequential, so the work is latency-bound; GPU kernel-launch overhead "
     "cancels the benefit. Training takes minutes per seed on a CPU."),
]:
    qa(q, a)

# ------------------------------------------------------------------ 7 demo + checklist
doc.add_heading("7. Live demo plan", 1)
bullets(doc, [
    "Open README.md and show the one-command reproduction.",
    "Run: CONFIG=configs/smoke.yaml ./run_all.sh (finishes in minutes) — show it training, evaluating and writing results_smoke/.",
    "Open results/figures/karate_partitions.png and explain red (cut) edges.",
    "Open configs/default.yaml to show hyper-parameters and seeds.",
])
doc.add_heading("8. Before you submit — checklist", 1)
bullets(doc, [
    "Fill in names, IDs, course and instructor on the report title page, slide 1 and README.",
    "Confirm the project choice (Project 3) with the instructor, as the assignment requires.",
    "Edit the AI-assistance statement (README §8, report Appendix B) to describe your own contribution truthfully.",
    "Double-check reference details against the original papers before submitting.",
    "Submit: source-code folder (with results/), the .docx report, the .pptx slides.",
])
doc.add_heading("9. Glossary", 1)
table(doc, ["Term", "Meaning"], [
    ["Edge-cut ratio", "cut edges / total edges (lower is better)"],
    ["Imbalance", "largest part size / (n/k) − 1 (0 = perfectly balanced)"],
    ["MDP", "Markov decision process: states, actions, transitions, rewards"],
    ["PPO", "Proximal Policy Optimization — clipped policy-gradient RL algorithm"],
    ["GAE", "Generalised Advantage Estimation"],
    ["GraphSAGE", "GNN layer: combine a node’s vector with the mean of its neighbours’"],
    ["Fiedler vector", "Laplacian eigenvector used by spectral bisection"],
    ["Wilcoxon signed-rank", "non-parametric paired test of whether two methods differ on the same graphs"],
    ["Ablation", "remove/replace one component to measure its contribution"],
    ["Action masking", "forbid invalid actions by zeroing their probability"],
], widths_cm=[4.0, 11.2], font_size=9.5)

out = R.P.deliv / "Discussion_Guide.docx"
doc.core_properties.author = "Amer Abdelhamid"
doc.core_properties.comments = ""
doc.save(out)
print("guide written to", out)

"""Build the presentation (.pptx, 12 slides, 16:9) from results/*.csv with python-pptx.
Native PowerPoint charts are used for the quantitative results; figures from
results/figures/ are used where PowerPoint has no native form (graphs, Pareto)."""
import argparse

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

from results_lib import LABEL, SHORT, Results

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=None)
args = ap.parse_args()
R = Results(args.config)
cfg, FIG = R.cfg, R.P.fig
has = lambda m: m in R.methods  # noqa: E731

NAVY = RGBColor(0x14, 0x21, 0x3D)
INK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x5B, 0x64, 0x70)
BLUE = RGBColor(0x25, 0x7D, 0xE0)    # partition A
ORANGE = RGBColor(0xF4, 0x72, 0x30)  # partition B
GRAYB = RGBColor(0xB8, 0xB8, 0xB8)
TINT = RGBColor(0xEE, 0xF3, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
HEAD, BODY = "Cambria", "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = 13.333, 7.5


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, s, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.02)
    lines = s if isinstance(s, list) else [s]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.size, r.font.bold, r.font.italic = Pt(size), bold, italic
        r.font.color.rgb, r.font.name = color, font
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        lead, rest = (it if isinstance(it, tuple) else (None, it))
        r0 = p.add_run()
        r0.text = "■  "
        r0.font.size, r0.font.color.rgb = Pt(size - 6), BLUE if i % 2 == 0 else ORANGE
        if lead:
            r = p.add_run()
            r.text = lead + " "
            r.font.bold, r.font.size, r.font.color.rgb, r.font.name = True, Pt(size), color, BODY
        r = p.add_run()
        r.text = rest
        r.font.size, r.font.color.rgb, r.font.name = Pt(size), color, BODY
    return tb


def title(slide, s, sub=None, dark=False):
    text(slide, 0.6, 0.38, W - 1.2, 0.8, s, size=34, bold=True, font=HEAD, color=WHITE if dark else NAVY)
    if sub:
        text(slide, 0.6, 1.12, W - 1.2, 0.45, sub, size=15, color=RGBColor(0xC9, 0xD3, 0xE3) if dark else MUTED,
             italic=True)
    motif(slide, W - 1.25, 0.55, dark)


def motif(slide, x, y, dark=False):
    """Recurring motif: two linked nodes, one per partition (the 'cut edge')."""
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x + 0.14), Inches(y + 0.14),
                                    Inches(x + 0.64), Inches(y + 0.14))
    ln.line.color.rgb = RGBColor(0xEC, 0x46, 0x47)
    ln.line.width = Pt(2.25)
    for dx, c in ((0, BLUE), (0.5, ORANGE)):
        o = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + dx), Inches(y), Inches(0.28), Inches(0.28))
        o.fill.solid()
        o.fill.fore_color.rgb = c
        o.line.color.rgb = WHITE if not dark else NAVY
        o.line.width = Pt(1.5)


def card(slide, x, y, w, h, head, body, accent=BLUE, size=14):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.adjustments[0] = 0.06
    box.fill.solid()
    box.fill.fore_color.rgb = TINT
    box.line.fill.background()
    box.shadow.inherit = False
    dot = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.25), Inches(y + 0.27), Inches(0.24), Inches(0.24))
    dot.fill.solid()
    dot.fill.fore_color.rgb = accent
    dot.line.fill.background()
    text(slide, x + 0.62, y + 0.17, w - 0.8, 0.45, head, size=17, bold=True, color=NAVY)
    if isinstance(body, list):
        text(slide, x + 0.3, y + 0.7, w - 0.55, h - 0.8, body, size=size, color=INK)
    else:
        text(slide, x + 0.3, y + 0.7, w - 0.55, h - 0.8, body, size=size, color=INK)


def stat(slide, x, y, w, value, label, color=BLUE):
    text(slide, x, y, w, 0.9, value, size=40, bold=True, color=color, font=HEAD)
    text(slide, x, y + 0.85, w, 0.7, label, size=13, color=MUTED)


def picture(slide, name, x, y, w=None, h=None):
    p = FIG / name
    if not p.exists():
        return None
    kw = {}
    if w:
        kw["width"] = Inches(w)
    if h:
        kw["height"] = Inches(h)
    return slide.shapes.add_picture(str(p), Inches(x), Inches(y), **kw)


def footer(slide, n, dark=False):
    text(slide, W - 1.1, H - 0.45, 0.6, 0.3, str(n), size=10, color=MUTED if not dark else GRAYB, align=PP_ALIGN.RIGHT)
    text(slide, 0.6, H - 0.45, 8, 0.3, "Project 3 · Balanced graph partitioning with GNN + RL", size=10,
         color=MUTED if not dark else GRAYB)


def style_chart(chart, legend=False):
    chart.font.size = Pt(12)
    chart.font.name = BODY
    chart.font.color.rgb = INK
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.TOP
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(11)
    va = chart.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE3, 0xE3)
    va.format.line.fill.background()
    va.tick_labels.font.color.rgb = MUTED
    va.tick_labels.number_format = "0.00"
    va.tick_labels.number_format_is_linked = False
    ca = chart.category_axis
    ca.format.line.color.rgb = RGBColor(0xBF, 0xBF, 0xBF)
    ca.tick_labels.font.color.rgb = INK


slides = []


def new(dark=False):
    s = prs.slides.add_slide(BLANK)
    bg(s, NAVY if dark else WHITE)
    slides.append(s)
    return s


# 1 ------------------------------------------------------------------ title
s = new(dark=True)
motif(s, 0.6, 1.2, dark=True)
text(s, 0.6, 1.8, 11.5, 1.8, "Balanced Graph Partitioning with Graph Neural Networks + Reinforcement Learning",
     size=40, bold=True, font=HEAD, color=WHITE)
text(s, 0.6, 3.85, 11, 0.5, "Project 3 — Multi-Objective Graph Partitioning Using GNN + RL", size=20,
     color=RGBColor(0xC9, 0xD3, 0xE3))
text(s, 0.6, 5.2, 11, 1.2, ["Amer Abdelhamid   ·   ID 320230079", "Course: ______________________"],
     size=16, color=GRAYB)
s.notes_slide.notes_text_frame.text = (
    "Introduce the team and the project. One sentence: we teach a graph neural network, with reinforcement "
    "learning, to split a graph into two equal halves while cutting as few edges as possible, and we compare it "
    "honestly with classical algorithms.")

# 2 ------------------------------------------------------------------ problem
s = new()
title(s, "Cut as few edges as possible — with equal halves", "Balanced graph partitioning (k = 2)")
bullets(s, 0.6, 1.8, 6.0, 3.8, [
    ("Input:", "an undirected graph G = (V, E)."),
    ("Output:", "two parts with at most ⌈n/2⌉ nodes each."),
    ("Goal:", "minimise the edge-cut ratio = cut edges / |E|."),
    ("Why it matters:", "load balancing in parallel computing, chip layout, community analysis."),
    ("Hard:", "balanced bisection is NP-complete → heuristics are used in practice."),
], size=17)
pic = picture(s, "karate_partitions.png", 6.9, 1.85, w=5.9)
text(s, 6.9, 5.4, 5.9, 0.5, "Zachary's karate club: red edges are cut. Blue / orange = the two parts.", size=12,
     color=MUTED, italic=True)
footer(s, 2)
s.notes_slide.notes_text_frame.text = (
    "Explain the objective and the constraint. Balance is a hard constraint here: no part may hold more than "
    "ceil(n/2) nodes. Point at the figure: every red edge is a cut edge; fewer red edges is better.")

# 3 ------------------------------------------------------------------ research questions
s = new()
title(s, "Research questions", "What we test, and against what")
rqs = [("RQ1", "Does GNN + PPO beat a greedy rule, RL without a GNN, and a GNN without RL?"),
       ("RQ2", "How does it compare with spectral bisection and Kernighan–Lin?"),
       ("RQ3", "Which components matter? (depth, node order, features)"),
       ("RQ4", "Does it generalise to larger graphs, unseen families and real networks?"),
       ("RQ5", "What happens when balance is a reward penalty instead of a hard mask?")]
for i, (k, q) in enumerate(rqs):
    y = 1.85 + i * 0.98
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.8), Inches(y), Inches(0.72), Inches(0.72))
    c.fill.solid()
    c.fill.fore_color.rgb = BLUE if i % 2 == 0 else ORANGE
    c.line.fill.background()
    tf = c.text_frame
    tf.text = k
    tf.paragraphs[0].runs[0].font.size = Pt(15)
    tf.paragraphs[0].runs[0].font.bold = True
    tf.paragraphs[0].runs[0].font.color.rgb = WHITE
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    text(s, 1.8, y + 0.1, 10.5, 0.6, q, size=19, color=INK)
footer(s, 3)
s.notes_slide.notes_text_frame.text = (
    "The baselines were chosen so that each one removes one ingredient: greedy removes learning, MLP+PPO removes "
    "the GNN, the GAP-style GNN removes RL. Spectral and Kernighan-Lin are the strong classical references.")

# 4 ------------------------------------------------------------------ data
s = new()
title(s, "Data and graph construction", "Synthetic families for training, held-out and real graphs for testing")
picture(s, "graph_families.png", 0.6, 1.75, w=12.1)
counts = R.per_graph[R.per_graph.method == "greedy"].groupby("set").graph.nunique().to_dict()
card(s, 0.6, 4.95, 3.9, 1.85, "Training", [f"SBM, random geometric, Watts–Strogatz, Barabási–Albert",
                                           f"n = 20–50, sampled on the fly"], BLUE, 13)
card(s, 4.7, 4.95, 3.9, 1.85, "Testing", [f"{counts.get('test_id', '?')} in-dist. · {counts.get('test_n100', '?')} n=100 · "
                                          f"{counts.get('test_n200', '?')} n=200",
                                          f"{counts.get('test_unseen', '?')} unseen (grid, power-law) · 4 real graphs"],
     ORANGE, 13)
card(s, 8.8, 4.95, 3.9, 1.85, "Node features", ["assignment one-hot, unassigned, current node,",
                                                 "degree, neighbour-part fractions, loads, t/n"], BLUE, 13)
footer(s, 4)
s.notes_slide.notes_text_frame.text = (
    "All graphs are generated with NetworkX or ship with it, so no download is needed. Validation and test sets "
    "use disjoint generator seeds from training, so there is no leakage. Real graphs: karate club, Les Miserables, "
    "Florentine families, Davis southern women.")

# 5 ------------------------------------------------------------------ architecture
s = new()
title(s, "GNN + PPO architecture", "Shared GraphSAGE encoder, actor-critic heads, masked actions")
boxes = [("Graph state", "features X (n×F)\nadjacency A", 0.6, TINT),
         ("GraphSAGE × 3", "mean aggregation\nresidual + LayerNorm\nhidden 64", 3.2, TINT),
         ("Readout", "h(current node)\n‖ mean pool ‖ max pool", 5.8, TINT)]
for head, body, x, col in boxes:
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.6), Inches(2.2), Inches(1.8))
    b.fill.solid()
    b.fill.fore_color.rgb = col
    b.line.color.rgb = BLUE
    b.line.width = Pt(1.5)
    text(s, x + 0.1, 2.7, 2.0, 0.5, head, size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    text(s, x + 0.1, 3.2, 2.0, 1.1, body.split("\n"), size=12, color=INK, align=PP_ALIGN.CENTER)
for head, body, y, col in [("Actor", "MLP → k logits\nmask full parts → softmax", 1.75, BLUE),
                           ("Critic", "MLP → V(s)", 3.75, ORANGE)]:
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(8.6), Inches(y), Inches(2.3), Inches(1.6))
    b.fill.solid()
    b.fill.fore_color.rgb = TINT
    b.line.color.rgb = col
    b.line.width = Pt(1.5)
    text(s, 8.7, y + 0.1, 2.1, 0.5, head, size=16, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    text(s, 8.7, y + 0.6, 2.1, 0.9, body.split("\n"), size=12, color=INK, align=PP_ALIGN.CENTER)
for x1, y1, x2, y2 in [(2.8, 3.5, 3.2, 3.5), (5.4, 3.5, 5.8, 3.5), (8.0, 3.3, 8.6, 2.55), (8.0, 3.7, 8.6, 4.55),
                       (10.9, 2.55, 11.4, 2.55), (10.9, 4.55, 11.4, 4.55)]:
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = MUTED
    c.line.width = Pt(1.75)
text(s, 11.45, 2.3, 1.6, 0.6, ["action a_t", "(part id)"], size=12, color=INK)
text(s, 11.45, 4.3, 1.6, 0.6, ["advantage", "(GAE)"], size=12, color=INK)
text(s, 0.6, 5.75, 12, 1.2, [
    f"PPO: clip 0.2 · γ = 1 · GAE λ = 0.95 · {cfg['ppo']['updates']} updates × {cfg['ppo']['batch_graphs']} episodes · "
    f"Adam lr {cfg['ppo']['lr']} · entropy 0.01",
    "Best checkpoint chosen on the validation set (never on test). Same budget for every learned method."],
     size=15, color=INK)
footer(s, 5)
s.notes_slide.notes_text_frame.text = (
    "The encoder runs on the whole graph at every step, so the decision for the current node can depend on "
    "the rest of the graph. Actor and critic share the encoder. Masking sets the logit of a full partition to "
    "minus a billion, so infeasible actions have zero probability.")

# 6 ------------------------------------------------------------------ MDP
s = new()
title(s, "Environment design (MDP)", "One node per step, in BFS order; the return equals the objective")
card(s, 0.6, 1.8, 5.9, 2.25, "State", ["graph + partial assignment + part loads", "+ current node + progress t/n"], BLUE, 15)
card(s, 6.8, 1.8, 5.9, 2.25, "Action + mask", ["choose part 0 or 1 for the current node",
                                              "full parts are masked → always feasible"], ORANGE, 15)
card(s, 0.6, 4.3, 5.9, 2.25, "Reward", ["r_t = −(new cut edges) · n / |E|",
                                        "Σ r_t = −n · cut ratio  (dense, exact)"], ORANGE, 15)
card(s, 6.8, 4.3, 5.9, 2.25, "Transition / termination", ["deterministic; next node in BFS order",
                                                         "γ = 1; episode ends after n steps"], BLUE, 15)
footer(s, 6)
s.notes_slide.notes_text_frame.text = (
    "Each edge is counted exactly once, when its second endpoint is assigned, so the sum of rewards is exactly "
    "minus n times the final cut ratio. Maximising return is therefore identical to minimising the cut. "
    "The soft variant removes the mask and subtracts lambda times the change in imbalance instead.")

# 7 ------------------------------------------------------------------ setup
s = new()
title(s, "Experimental setup and baselines", "Every baseline removes one ingredient of the proposed method")
bullets(s, 0.6, 1.8, 6.3, 4.8, [
    ("Random:", "random balanced split (floor)."),
    ("Greedy (BFS):", "same order, most-neighbours rule → removes learning."),
    ("MLP + PPO:", "no message passing → removes the GNN."),
    ("GAP-style GNN:", "unsupervised expected-cut loss → removes RL."),
    ("Spectral / Kernighan–Lin:", "strong classical references."),
    ("+ KL refinement:", "local search started from each method's output."),
], size=16)
card(s, 7.2, 1.8, 5.5, 4.6, "Protocol", [
    f"{len(cfg['seeds'])} seeds for every stochastic method",
    "mean ± std over seeds; Wilcoxon signed-rank",
    "  test on per-graph cut ratios",
    "equal training budget for learned methods",
    "test sets never used for selection",
    "runtime: batch size 1, one CPU thread",
    f"λ sweep: {', '.join(map(str, cfg['sweep_lambdas']))} × {len(cfg['sweep_seeds'])} seeds"], BLUE, 15)
footer(s, 7)
s.notes_slide.notes_text_frame.text = (
    "Fairness: same features, same training graphs, same network width and same number of PPO updates for all "
    "learned methods, and checkpoint selection on validation only.")

# 8 ------------------------------------------------------------------ main results
s = new()
MAIN = [m for m in ["random", "greedy", "gap", "mlp_ppo", "gnn_ppo", "spectral", "kernighan_lin"] if has(m)]
MAIN = sorted(MAIN, key=lambda m: -R.cr(m)[0])
title(s, "Main result: in-distribution test graphs",
      f"Edge-cut ratio, mean over {len(cfg['seeds'])} seeds (lower is better)")
cd = CategoryChartData()
cd.categories = [SHORT[m] for m in MAIN]
cd.add_series("Cut ratio", [round(R.cr(m)[0], 4) for m in MAIN])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.6), Inches(1.7), Inches(7.6), Inches(5.0), cd)
ch = gf.chart
style_chart(ch)
plot = ch.plots[0]
plot.gap_width = 60
plot.has_data_labels = True
plot.data_labels.number_format = "0.000"
plot.data_labels.number_format_is_linked = False
plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
plot.data_labels.font.size = Pt(11)
for i, m in enumerate(MAIN):
    pt = plot.series[0].points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = BLUE if m == "gnn_ppo" else GRAYB
d_g, d_m = R.rel("gnn_ppo", "greedy"), R.rel("gnn_ppo", "mlp_ppo")
stat(s, 8.7, 1.9, 4.2, f"{R.cr('gnn_ppo')[0]:.3f}", f"GNN + PPO cut ratio (± {R.cr('gnn_ppo')[1]:.3f} over seeds)")
stat(s, 8.7, 3.55, 4.2, f"{d_g:+.0f}%", "vs Greedy with the same node order", ORANGE if d_g > 0 else BLUE)
_ne, _ns, _em = R.escape("gnn_ppo")
stat(s, 8.7, 5.2, 4.2, f"{_em:.3f}", f"{_ne} of {_ns} seeds escape the greedy optimum (spectral: {R.cr('spectral')[0]:.3f})",
     BLUE if _em < R.cr("spectral")[0] else ORANGE)
footer(s, 8)
s.notes_slide.notes_text_frame.text = (
    "Read the chart from the bottom (best) up. " + R.compare("gnn_ppo", "greedy") + ". " +
    R.compare("gnn_ppo", "mlp_ppo") + ". " + R.compare("gnn_ppo", "gap") + ". " +
    R.compare("gnn_ppo", "spectral") + ". " + R.compare("gnn_ppo", "kernighan_lin") + ". " +
    f"Per-seed test cuts: " + ", ".join(f"seed {k}: {v:.3f}" for k, v in R.per_seed("gnn_ppo").items()) +
    ". Training is bimodal: seeds either converge to the greedy rule or escape it and beat spectral.")

# 9 ------------------------------------------------------------------ ablation + generalization
s = new()
title(s, "Ablations and generalization", "Trained on n = 20–50 only; tested up to n = 200 and on unseen topologies")
GEN = [m for m in ["greedy", "spectral", "mlp_ppo", "gnn_ppo"] if has(m)]
GS = ["test_id", "test_n100", "test_n200", "test_unseen", "test_real"]
cd = CategoryChartData()
cd.categories = ["In-dist.", "n = 100", "n = 200", "Unseen fam.", "Real"]
for m in GEN:
    cd.add_series(SHORT[m], [round(R.cr(m, g)[0], 4) for g in GS])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.7), Inches(7.4), Inches(5.0), cd)
ch = gf.chart
style_chart(ch, legend=True)
ch.plots[0].gap_width = 70
for ser, col in zip(ch.plots[0].series, [GRAYB, RGBColor(0x6B, 0x72, 0x80), ORANGE, BLUE]):
    ser.format.fill.solid()
    ser.format.fill.fore_color.rgb = col
ABL = [m for m in ["abl_gnn_1layer", "abl_random_order", "abl_no_nbr_feats", "mlp_ppo"] if has(m)]
rows = [("Variant", "Cut", "Δ")] + [(SHORT[m], f"{R.cr(m)[0]:.3f}", f"{R.rel(m, 'gnn_ppo'):+.1f}%") for m in ABL]
rows.insert(1, ("GNN+PPO (full)", f"{R.cr('gnn_ppo')[0]:.3f}", "—"))
tb = s.shapes.add_table(len(rows), 3, Inches(8.4), Inches(1.9), Inches(4.4), Inches(0.45 * len(rows))).table
tb.columns[0].width, tb.columns[1].width, tb.columns[2].width = Inches(2.4), Inches(1.0), Inches(1.0)
for i, row in enumerate(rows):
    for j, v in enumerate(row):
        c = tb.cell(i, j)
        c.text = v
        r = c.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.name = Pt(13), BODY
        r.font.bold = i == 0 or i == 1
        r.font.color.rgb = WHITE if i == 0 else INK
        c.fill.solid()
        c.fill.fore_color.rgb = NAVY if i == 0 else (TINT if i % 2 else WHITE)
text(s, 8.4, 2.0 + 0.45 * len(rows), 4.4, 1.2, "Ablations on in-distribution test graphs. Positive Δ = more edges "
     "cut than the full model.", size=12, color=MUTED, italic=True)
footer(s, 9)
abl_notes = "; ".join(f"{SHORT[m]}: {R.rel(m, 'gnn_ppo'):+.1f}%" for m in ABL)
s.notes_slide.notes_text_frame.text = (
    f"Ablations relative to the full model: {abl_notes}. Generalization: GNN+PPO "
    f"{R.f('gnn_ppo', 'test_id', False)} in-distribution, {R.f('gnn_ppo', 'test_n100', False)} at n=100, "
    f"{R.f('gnn_ppo', 'test_n200', False)} at n=200, {R.f('gnn_ppo', 'test_unseen', False)} on unseen families.")

# 10 ----------------------------------------------------------------- trade-off + refinement
s = new()
title(s, "Cut vs balance, and learned starts for local search", "RQ5 and the hybrid GNN + PPO + Kernighan–Lin")
picture(s, "pareto_sweep.png", 0.6, 1.7, h=4.6)
st = R.sweep_table()
lines = []
if not st.empty:
    lo, hi = st.iloc[0], st.iloc[-1]
    lines = [f"λ = {lo['lambda']:g}: cut {lo.cut:.3f}, imbalance {lo.imb:.2f}",
             f"λ = {hi['lambda']:g}: cut {hi.cut:.3f}, imbalance {hi.imb:.2f}",
             "→ low λ collapses to one part;", "   only the mask guarantees feasibility"]
card(s, 8.2, 1.75, 4.5, 2.4, "Soft penalty sweep", lines, ORANGE, 13)
if has("gnn_ppo+kl"):
    card(s, 8.2, 4.35, 4.5, 2.4, "KL refinement from…", [
        f"random start:      {R.cr('kernighan_lin')[0]:.3f}",
        f"spectral start:    {R.cr('spectral+kl')[0]:.3f}",
        f"GNN + PPO start: {R.cr('gnn_ppo+kl')[0]:.3f}"], BLUE, 14)
footer(s, 10)
s.notes_slide.notes_text_frame.text = (
    "Left: each blue point is the soft-penalty agent trained with a different lambda. Small lambda gives low cut but "
    "unbalanced parts; large lambda gives balance at a higher cut. Right: Kernighan-Lin refinement started from "
    "different partitions; the learned partition is used as a fast, good initial solution.")

# 11 ----------------------------------------------------------------- conclusion
s = new(dark=True)
title(s, "Limitations, conclusion and future work", dark=True)
concl = [
    f"GNN + PPO always returns feasible partitions; cut ratio {R.cr('gnn_ppo')[0]:.3f} "
    f"({'better' if R.better('gnn_ppo', 'greedy') else 'worse'} than greedy, "
    f"{'better' if R.better('gnn_ppo', 'mlp_ppo') else 'worse'} than RL without a GNN).",
    f"Spectral ({R.cr('spectral')[0]:.3f}) and Kernighan–Lin ({R.cr('kernighan_lin')[0]:.3f}) remain strong; "
    "the policy is most useful as a fast initialiser.",
    "Limitations: single irrevocable pass, small graphs (≤ 200 nodes), k = 2, no METIS comparison.",
    "Future: learned local search, k > 2, sparse GNNs + multilevel coarsening, SNAP graphs.",
]
tb = s.shapes.add_textbox(Inches(0.6), Inches(1.7), Inches(12), Inches(4.8)).text_frame
tb.word_wrap = True
for i, c in enumerate(concl):
    p = tb.paragraphs[0] if i == 0 else tb.add_paragraph()
    p.space_after = Pt(16)
    r0 = p.add_run()
    r0.text = "●  "
    r0.font.color.rgb = BLUE if i % 2 == 0 else ORANGE
    r0.font.size = Pt(14)
    r = p.add_run()
    r.text = c
    r.font.size, r.font.color.rgb, r.font.name = Pt(19), WHITE, BODY
footer(s, 11, dark=True)
s.notes_slide.notes_text_frame.text = (
    "Be honest about what the results show. The method is a standard combination (GraphSAGE + PPO), so the "
    "contribution is the controlled evaluation, the masked formulation and the hybrid with local search, not a "
    "new algorithm.")

# 12 ----------------------------------------------------------------- reproducibility
s = new()
title(s, "Reproducibility and references")
card(s, 0.6, 1.6, 6.0, 4.9, "Run everything", [
    "pip install -r requirements.txt",
    "./run_all.sh                  # full run",
    "CONFIG=configs/smoke.yaml ./run_all.sh",
    "",
    "configs/default.yaml — all hyper-parameters",
    "results/ — CSVs, checkpoints, figures",
    f"seeds: {', '.join(map(str, cfg['seeds']))}; CPU only, ~6 min on 56 cores"], BLUE, 14)
refs = ["[1] Kernighan & Lin, Bell Syst. Tech. J., 1970", "[2] Fiedler, Czech. Math. J., 1973",
        "[4] Karypis & Kumar (METIS), SIAM J. Sci. Comput., 1998", "[6] Hamilton et al. (GraphSAGE), NeurIPS 2017",
        "[9] Schulman et al. (PPO), arXiv:1707.06347", "[11] Khalil et al., NeurIPS 2017",
        "[14] Nazi et al. (GAP), arXiv:1903.00614", "[15] Gatti et al., JMLR 2022",
        "Full list in the report."]
text(s, 7.0, 1.7, 5.8, 4.8, refs, size=13, color=INK)
footer(s, 12)
s.notes_slide.notes_text_frame.text = "Offer a live demo: CONFIG=configs/smoke.yaml ./run_all.sh runs end-to-end in minutes."

out = R.P.deliv / "GNN_RL_Graph_Partitioning_Presentation.pptx"
prs.core_properties.author = "Amer Abdelhamid"
prs.core_properties.comments = ""
prs.save(out)
print("slides written to", out)

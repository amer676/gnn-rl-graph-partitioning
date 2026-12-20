#!/usr/bin/env bash
# Reproduce every experiment, figure and document.
#   ./run_all.sh                         full run  (configs/default.yaml -> results/)
#   CONFIG=configs/smoke.yaml ./run_all.sh   2-3 minute smoke test (-> results_smoke/)
# Env vars: PY (python executable), JOBS (parallel training processes, 2 threads each)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
JOBS=${JOBS:-6}
THREADS=${THREADS:-2}
CONFIG=${CONFIG:-configs/default.yaml}
OUT=$($PY -c "import yaml; print(yaml.safe_load(open('$CONFIG'))['out'])")
mkdir -p "$OUT/logs"
echo "== config $CONFIG -> $OUT, $JOBS parallel jobs, $(date)"

$PY scripts/make_data.py --config "$CONFIG"

# One process per (variant, seed) so all cores stay busy.
$PY - "$CONFIG" > "$OUT/jobs.txt" <<'PYEOF'
import sys, yaml
c = yaml.safe_load(open(sys.argv[1]))
for v in ["gnn_ppo", "mlp_ppo", "gap", *[x for x in c["variants"] if x not in ("gnn_ppo", "mlp_ppo")]]:
    for s in c["seeds"]:
        print(v, s)
for lam in c["sweep_lambdas"]:
    for s in c["sweep_seeds"]:
        print(f"soft_l{lam}", s)
PYEOF
echo "== training $(wc -l < "$OUT/jobs.txt") runs"
T0=$(date +%s)
xargs -P "$JOBS" -L 1 sh -c \
  "$PY scripts/train.py --config $CONFIG --variant \$0 --seeds \$1 --threads $THREADS > $OUT/logs/\$0_s\$1.txt 2>&1 || { echo FAILED \$0 \$1; tail -20 $OUT/logs/\$0_s\$1.txt; exit 255; }" \
  < "$OUT/jobs.txt"
echo "== training done in $(( $(date +%s) - T0 ))s"

$PY scripts/evaluate.py --config "$CONFIG" --jobs "$JOBS"
$PY scripts/eval_sweep.py --config "$CONFIG"
$PY scripts/plots.py --config "$CONFIG"
$PY scripts/build_report.py --config "$CONFIG"
$PY scripts/build_slides.py --config "$CONFIG"
$PY scripts/build_guide.py --config "$CONFIG"
echo "== ALL DONE $(date). Results: $OUT/ (summary.csv, stats.txt, figures/, deliverables/)"

#!/usr/bin/env bash
# One-shot runner for a fresh Linux box (CPU only):
#   setup -> smoke test and full run in parallel -> everything in results/ and results_smoke/
set -uo pipefail
cd "$(dirname "$0")"
THREADS=$(nproc)
JOBS=${JOBS:-$(( THREADS / 3 > 42 ? 42 : THREADS / 3 ))}
echo "== $(date) host $(hostname), $THREADS threads, JOBS=$JOBS"
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null; then
    uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch \
      && uv pip install --python .venv/bin/python networkx numpy scipy pandas matplotlib pyyaml python-docx python-pptx || exit 1
  else
    python3 -m venv .venv && .venv/bin/pip install -q --index-url https://download.pytorch.org/whl/cpu torch \
      && .venv/bin/pip install -q networkx numpy scipy pandas matplotlib pyyaml python-docx python-pptx || exit 1
  fi
fi
.venv/bin/python -c "import torch, networkx, docx, pptx; print('torch', torch.__version__)" || exit 1
echo "== $(date) setup done"
( CONFIG=configs/smoke.yaml PY=.venv/bin/python JOBS=8 ./run_all.sh > smoke.log 2>&1 \
    && echo "== $(date) SMOKE OK" || echo "== $(date) SMOKE FAILED (see smoke.log)" ) &
CONFIG=configs/default.yaml PY=.venv/bin/python JOBS=$JOBS ./run_all.sh > full.log 2>&1 \
  && echo "== $(date) FULL OK" || echo "== $(date) FULL FAILED (see full.log)"
wait

#!/bin/bash
# The closed-loop grid as seven processes sharing one GPU (one per strategy and RTC horizon), merged at
# the end. Each process runs every delay over the same evaluation episodes, so the merge is exact.
set -euo pipefail
CKPT=${1:-outputs/smolvla_sim/final}
PY=${PY:-python}
export MUJOCO_GL=${MUJOCO_GL:-egl} OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}
mkdir -p results/parts logs
pids=()
run() {
  name=$1
  shift
  $PY -m so101_lsim.evaluate --checkpoint "$CKPT" "$@" --out "results/parts/$name.json" > "logs/eval_$name.log" 2>&1 &
  pids+=($!)
}
run sync50 --strategies sync50
run sync --strategies sync
run naive --strategies naive
run id10 --strategies rtc-id --rtc-horizons 10
run idlo --strategies rtc-id --rtc-horizons leftover
run vjp10 --strategies rtc-vjp --rtc-horizons 10
run vjplo --strategies rtc-vjp --rtc-horizons leftover
for pid in "${pids[@]}"; do
  wait "$pid" || { echo "an evaluation process failed; see logs/eval_*.log" >&2; exit 1; }
done
$PY -m so101_lsim.evaluate --merge results/parts/*.json --out results/closed_loop.json

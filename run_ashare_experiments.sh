#!/usr/bin/env bash
set -euo pipefail

# 45-run A-share 40-feature pure-LOB experiment matrix:
# 5 models x horizons k={10,50,100} (k-index 1,3,4) x seeds={42,1,2}
# Usage:
#   HF_TOKEN=... GPU=0 bash run_ashare_experiments.sh

DATA="${DATA:-data/ashare_5stocks_20d_40f.npz}"
GPU="${GPU:-0}"
PYTHON="${PYTHON:-python}"
RESULTS="${RESULTS:-results_ashare}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "$RESULTS"
export CUDA_VISIBLE_DEVICES="$GPU"

if [[ ! -s "$DATA" ]]; then
  echo "Dataset $DATA not found; running ashare_prepare_data.py ..."
  "$PYTHON" ashare_prepare_data.py --out "$DATA"
fi

run_one() {
  local output="$1"; shift
  if [[ -s "$output" ]]; then
    echo "SKIP completed: $output"
    return
  fi
  echo "RUN: $output"
  # shellcheck disable=SC2086
  "$PYTHON" ashare_train.py --data "$DATA" --out "$output" "$@" $EXTRA_ARGS
}

for spec in "1 10" "3 50" "4 100"; do
  read -r k_index k <<< "$spec"
  for seed in 42 1 2; do
    for model in deeplob vglob sal pvslob pvslob_ca; do
      run_one "$RESULTS/${model}_k${k}_seed${seed}.json" \
        --model "$model" --k-index "$k_index" --seed "$seed"
    done
  done
done

echo "Completed A-share matrix. JSON files:"
find "$RESULTS" -maxdepth 1 -name '*.json' | wc -l

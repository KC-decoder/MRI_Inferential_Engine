#!/usr/bin/env bash
# Full benchmark suite. Stop the GPU workers first (`docker compose stop worker-totalseg worker-brats`)
# so they do not compete for the GPUs. Results: benchmarks/results/*.json, summary: benchmarks/RESULTS.md
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export PYTHONPATH=$PWD TOTALSEG_HOME_DIR=$PWD/data/weights/totalsegmentator
mkdir -p benchmarks/results
$PY benchmarks/bench_models.py --model monai_brats_mri --device cuda:1 --repeats 20 --out benchmarks/results/brats.json
$PY benchmarks/bench_models.py --model totalsegmentator_mri --device cuda:0 --repeats 3 --out benchmarks/results/totalseg_default.json
$PY benchmarks/bench_models.py --model totalsegmentator_mri --mode fast --precisions fp16 --device cuda:0 --repeats 3 \
    --out benchmarks/results/totalseg_fast.json
$PY benchmarks/bench_dual_gpu.py --model totalsegmentator_mri --studies 12 --out benchmarks/results/dual_gpu_totalseg.json
$PY benchmarks/bench_dual_gpu.py --model monai_brats_mri --studies 60 --out benchmarks/results/dual_gpu_brats.json
$PY benchmarks/summarize.py benchmarks/results > benchmarks/RESULTS.md
cat benchmarks/RESULTS.md

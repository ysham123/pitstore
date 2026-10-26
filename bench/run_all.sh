#!/usr/bin/env bash
# Runs every benchmark and the look-ahead demo, writing results to bench/results
# and demo/results. Expects a Release build (cmake --preset release && cmake
# --build --preset release) and the Python module installed (pip install -e .).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}

mkdir -p bench/results demo/results
./build/release/pitstore_bench --json bench/results/cpp_bench.json | tee bench/results/cpp_bench.txt
"$PY" bench/compare_pandas.py --json bench/results/pandas_compare.json | tee bench/results/pandas_compare.txt
"$PY" demo/lookahead_demo.py --json demo/results/lookahead.json | tee demo/results/lookahead.txt

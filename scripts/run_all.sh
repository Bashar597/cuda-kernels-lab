#!/usr/bin/env bash
# Build, test, benchmark and plot everything. Needs an NVIDIA GPU.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! nvidia-smi > /dev/null 2>&1; then
  echo "No NVIDIA GPU found. In Colab: Runtime > Change runtime type > T4 GPU." >&2
  exit 1
fi
export PATH="$PATH:/usr/local/cuda/bin"
mkdir -p results

echo "== Environment"
{
  nvidia-smi
  nvcc --version
  cmake --version | head -n 1
  python3 -c "import torch; print('PyTorch', torch.__version__, 'built for CUDA', torch.version.cuda)"
} | tee results/env.txt

echo "== Build"
cmake -S . -B build
cmake --build build -j

echo "== Correctness tests"
./build/test_kernels | tee results/tests.txt

echo "== Benchmarks (a few minutes)"
./build/bench results

echo "== Charts"
python3 scripts/plot_results.py results

echo "== PyTorch extension (the build takes a few minutes)"
python3 -m pip install -q --no-build-isolation .
python3 -m pytest python/tests -v | tee results/pytest.txt

echo "== Raw numbers"
head -n 100 results/*.csv

echo "== Done. Everything is in results/"

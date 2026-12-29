# CUDA kernels lab

The core math of a transformer in plain CUDA C++: matrix multiply, softmax and LayerNorm. Each kernel is checked for correctness and timed. Matrix multiply is compared with cuBLAS, NVIDIA's own library, and all three can be called from PyTorch.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Bashar597/cuda-kernels-lab/blob/main/notebooks/colab_run.ipynb)

## Results

On a T4, the best version (v4b, 128x128 blocks) reaches **2,609 GFLOPS at 4096x4096, 64% of cuBLAS** and 42 times the naive version.

![Matrix multiply throughput by version and size](results/sgemm_gflops.png)

![Share of cuBLAS speed at 4096x4096](results/sgemm_percent_of_cublas.png)

![Softmax and LayerNorm bandwidth by row length](results/row_kernels_bandwidth.png)

All 119 correctness checks and 51 PyTorch tests passed on the same GPU. The full tables are in [results/SUMMARY.md](results/SUMMARY.md), and the machine is described in [results/env.txt](results/env.txt).

The share of cuBLAS depends on the size. cuBLAS peaks at 6,104 GFLOPS at N=1024, where v4b reaches 43% of it, and drops to 4,108 at N=4096. The T4's 70 W power limit is a likely cause. During this run `nvidia-smi` reported the power cap as active several times, with the clock down from 1,590 MHz to between 1,035 and 1,260 MHz, but the log doesn't show which kernel was running at the time.

Expect speeds to move by several percent between runs. The same matrix multiply code reached 2,425 GFLOPS (61% of cuBLAS) the day before.

## Matrix multiply, step by step

Each version computes the same thing, `C = A * B` in FP32, and changes one idea.

| Version | What changes | Why it should help |
|---|---|---|
| [v1 naive](src/sgemm/v1_naive.cu) | One thread computes one output, reading global memory directly | The starting point |
| [v2 coalesced](src/sgemm/v2_coalesced.cu) | Neighboring threads take neighboring columns instead of rows | The 32 threads of a warp read adjacent addresses, so the GPU merges their reads |
| [v3 shared-memory tiles](src/sgemm/v3_smem_tiled.cu) | Each block copies 32x32 tiles into fast on-chip memory | Each value loaded from global memory is used 32 times |
| [v4 register tiles](src/sgemm/v4_register_tiled.cu) | Each thread computes a small patch of outputs, with the sums in registers | An 8x8 patch does 64 multiply-adds for 16 shared-memory reads, where v3 needs 128 |

### What v4 costs: occupancy

A T4 core (SM) runs up to 32 warps at once and has 65,536 registers to share between them. The compiler reports 121 registers per thread for the 8x8 patch, allocated as 128. That leaves room for 65,536 / 128 = 512 threads, or 16 warps: half the maximum. The 4x4 patch needs 72 registers, which allows 28 warps by the same sum. Its blocks hold 8 warps each, so only 3 whole blocks fit: 24 warps. It also gets fewer multiply-adds out of each read. The profiler agrees: it measured 15 active warps for the 8x8 patch and 23 for the 4x4 patch.

Three settings at N=4096 and N=512:

| Block | Patch | N=512 | N=4096 |
|---|---|---|---|
| 64x64x16 | 4x4 | **2,063** | 1,768 |
| 64x64x16 | 8x8 | 1,496 | 1,957 |
| 128x128x16 | 8x8 | 1,539 | **2,609** |

GFLOPS. On large matrices the block size matters most. A 128x128 block does 64 multiply-adds for each value it loads from global memory, and a 64x64 block does 32. On the smallest matrix the 4x4 patch wins.

## Softmax and LayerNorm

These do little math per number, so memory speed is the limit and they are scored in GB/s. The score counts each input read once and each output written once, so a kernel gets no credit for reading the same data again.

- [Softmax v1](src/softmax/v1_three_pass.cu) reads each row three times: find the max, sum the exponentials, divide.
- [Softmax v2](src/softmax/v2_online_warp.cu) finds the max and the sum in the same pass. When a larger value turns up, it rescales the sum so far. That leaves two reads per row.
- [LayerNorm](src/layernorm/v1_welford.cu) uses Welford's method for the mean and variance in one pass. It stays accurate when the mean is large, where the usual sum-of-squares shortcut loses its digits in FP32.

The online version was expected to win everywhere. It wins clearly only on the longest rows: 129 against 103 GB/s at length 8192. At length 2048 and below the two are within 3% of each other. Counting its repeated reads, v1 moves 448 to 482 GB/s on rows of 512 and below, which is more than the T4's memory can deliver (320 GB/s), so those extra reads must come partly from cache and cost little. The [profiler](#what-the-profiler-shows) confirms it. Reading less only pays off once rows get long.

Two fixes got the online version this far:

- **One exponential per value, with no branch.** The first version had an `if` with a different `expf` on each side. When threads in a warp disagree, the warp runs both sides. Both exponents equal `-|v - max|`, so one call covers both cases. Timed side by side, this was 5 to 23% faster, depending on the row length.
- **A fairer benchmark.** These kernels used to be timed right after the large matrix multiplies. The first online version scored up to 28% lower there than when timed on its own, most likely because the GPU was hot and had lowered its clock. They now run first.

In all three, one warp handles one row and its threads combine their partial results with warp shuffles.

## What the profiler shows

NVIDIA's Nsight Compute reads the GPU's hardware counters while a kernel runs. These are single launches on a T4 at N=2048. The full table is in [results/profile.csv](results/profile.csv), and [scripts/profile.py](scripts/profile.py) makes it.

| Version | Time, ms | Read from GPU memory, MB | Used part of each 32-byte read | Shared-memory loads, millions |
|---|---|---|---|---|
| v1 naive | 280.4 | 2,228 | 12.5% | 0 |
| v2 coalesced | 22.2 | 1,653 | 82.5% | 0 |
| v3 shared-memory tiles | 16.5 | 1,589 | 100% | 336 |
| v4b, block 64x64, patch 8x8 | 5.8 | 480 | 90% | 17 |
| v4b, block 128x128, patch 8x8 | 4.8 | 210 | 82.5% | 17 |

- **Coalescing:** v1 uses 4 bytes of every 32-byte piece it fetches. v2 runs exactly as many instructions and is 13 times faster, only because neighboring threads want neighboring data.
- **Register tiles:** v4b runs 20 times fewer shared-memory load instructions than v3. Reusing each value 8 times gives part of that. The rest most likely comes from the compiler merging neighboring reads into wide ones.
- **Bigger blocks:** going from 64x64 to 128x128 cuts the data read from GPU memory by more than half.
- **What limits v4b now:** not memory. It uses 15% of the memory bandwidth, so further gains would have to come from the math side.
- **Softmax and LayerNorm:** both use 72 to 82% of the memory bandwidth, so they are memory-bound.
- **Why three-pass softmax keeps up on short rows:** at length 512 it reads 164 MB from GPU memory for a 134 MB input, not three times the input. The repeats come from cache. At length 8192 it reads 510 MB, against 360 MB for the online version.

The fast matrix multiplies run quicker here than in the benchmark (4.8 against 5.9 ms for the best one), while v1 takes the same time in both. The benchmark repeats each kernel back to back, so this fits the power limit described under [Results](#results).

## Run it

**On free Colab:**

1. Open the notebook with the badge above.
2. Check that the runtime is a T4 (Runtime > Change runtime type).
3. Choose Runtime > Run all.

**On a Linux machine with an NVIDIA GPU, the CUDA toolkit and PyTorch:**

```bash
bash scripts/run_all.sh
```

To profile the kernels, with Nsight Compute (`ncu`) on the path:

```bash
python scripts/profile.py
```

The build targets the T4. For another GPU, run the CMake step yourself with `-DCMAKE_CUDA_ARCHITECTURES=native`.

**From PyTorch:**

```bash
pip install --no-build-isolation .
```

```python
import torch, labops

a = torch.randn(1000, 1000, device="cuda")
c = labops.matmul(a, a)       # same result as torch.matmul(a, a)
p = labops.softmax(a)         # over the last dimension
y = labops.layernorm(a)
```

By default, `labops.matmul` picks between two v4b settings by the size of the result. It uses the 128x128 block when the result fills at least 32 of those blocks and neither side is shorter than 128. Otherwise it uses the 64x64 block with the 4x4 patch. A small result makes too few large blocks to keep the T4's 40 cores busy.

Measured through PyTorch on a T4, in GFLOPS:

| N | 128 | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|---|
| Fixed 64x64 block, 8x8 patch (the old default) | 62 | 284 | 912 | 2,121 | 2,160 | 2,061 |
| Picked by size | 111 | 570 | 1,245 | 2,438 | 2,681 | 2,741 |
| `torch.matmul` | 129 | 661 | 2,689 | 5,134 | 5,112 | 4,027 |

The rule is simple, so it isn't always the best choice. For a 100x8192 result, the large block was 13% faster than the one it picks. Pass `version=` to choose a kernel yourself.

## How it is tested

[`tests/test_kernels.cu`](tests/test_kernels.cu) compares small matrix multiplies with a CPU loop and large ones with cuBLAS, including sizes that don't divide evenly into tiles. Softmax and LayerNorm are compared with FP64 CPU versions, including rows of values near 1000 and rows masked with negative infinity. Guard values around every output catch out-of-bounds writes. [`python/tests`](python/tests/test_labops.py) compares the PyTorch operators with PyTorch's own.

Benchmarks use GPU event timers and report the median of 20 runs after 3 warm-up runs.

## Limitations

- FP32 only, and no use of the Tensor Cores.
- Tuned for and measured on the T4 only.
- The PyTorch operators have no gradients, so they work for inference, not training.

## References

- Simon Boehm, [How to Optimize a CUDA Matmul Kernel for cuBLAS-like Performance](https://siboehm.com/articles/22/CUDA-MMM). The order of the matrix multiply steps follows this article.
- Maxim Milakov and Natalia Gimelshein, [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867).
- [Welford's online algorithm](https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Welford's_online_algorithm).
- NVIDIA, [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/).

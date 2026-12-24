# CUDA kernels lab

The core math of a transformer in plain CUDA C++: matrix multiply, softmax and LayerNorm. Each kernel is checked for correctness and timed. Matrix multiply is compared with cuBLAS, NVIDIA's own library, and all three can be called from PyTorch.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Bashar597/cuda-kernels-lab/blob/main/notebooks/colab_run.ipynb)

## Results

Not measured yet. The numbers and charts go here after the first run on a T4.

## Matrix multiply, step by step

Each version computes the same thing, `C = A * B` in FP32, and changes one idea.

| Version | What changes | Why it should help |
|---|---|---|
| [v1 naive](src/sgemm/v1_naive.cu) | One thread computes one output, reading global memory directly | The starting point |
| [v2 coalesced](src/sgemm/v2_coalesced.cu) | Neighboring threads take neighboring columns instead of rows | The 32 threads of a warp read adjacent addresses, so the GPU merges their reads |
| [v3 shared-memory tiles](src/sgemm/v3_smem_tiled.cu) | Each block copies 32x32 tiles into fast on-chip memory | Each value loaded from global memory is used 32 times |
| [v4 register tiles](src/sgemm/v4_register_tiled.cu) | Each thread computes a small patch of outputs, with the sums in registers | An 8x8 patch does 64 multiply-adds for 16 shared-memory reads, where v3 needs 128 |

### What v4 costs: occupancy

A T4 core (SM) runs up to 32 warps at once and has 65,536 registers to share between them. The compiler reports 121 registers per thread for the 8x8 patch, allocated as 128. That leaves room for 65,536 / 128 = 512 threads, or 16 warps: half the maximum. The 4x4 patch needs 72 registers, which allows 28 warps by the same sum, but it gets fewer multiply-adds out of each read. The benchmark runs both, along with a larger block size, to see which side of the trade wins.

## Softmax and LayerNorm

These do little math per number, so memory speed is the limit and they are scored in GB/s. The score counts each input read once and each output written once, so a kernel gets no credit for reading the same data again.

- [Softmax v1](src/softmax/v1_three_pass.cu) reads each row three times: find the max, sum the exponentials, divide.
- [Softmax v2](src/softmax/v2_online_warp.cu) finds the max and the sum in the same pass. When a larger value turns up, it rescales the sum so far. That leaves two reads per row.
- [LayerNorm](src/layernorm/v1_welford.cu) uses Welford's method for the mean and variance in one pass. It stays accurate when the mean is large, where the usual sum-of-squares shortcut loses its digits in FP32.

In all three, one warp handles one row and its threads combine their partial results with warp shuffles.

## Run it

**On free Colab:**

1. Open the notebook with the badge above.
2. Check that the runtime is a T4 (Runtime > Change runtime type).
3. Choose Runtime > Run all.

**On a Linux machine with an NVIDIA GPU, the CUDA toolkit and PyTorch:**

```bash
bash scripts/run_all.sh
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

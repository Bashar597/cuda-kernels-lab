// v1: one thread computes one output element straight from global memory.
//
// The row comes from threadIdx.x, so the 32 threads of a warp sit on 32
// different rows of A. At every step k they read A[row][k] with addresses K
// floats apart: 32 separate memory requests. v2 fixes exactly this.
#include "common.cuh"
#include "sgemm.h"

namespace lab {
namespace {

constexpr int kBlock = 32;

__global__ void naive_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  const int col = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= M || col >= N) return;

  float sum = 0.0f;
  for (int k = 0; k < K; ++k) {
    sum += A[row * K + k] * B[k * N + col];
  }
  C[row * N + col] = sum;
}

}  // namespace

void sgemm_v1_naive(const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream) {
  const dim3 block(kBlock, kBlock);
  const dim3 grid(ceil_div(M, kBlock), ceil_div(N, kBlock));
  naive_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
  CUDA_CHECK_LAUNCH();
}

}  // namespace lab

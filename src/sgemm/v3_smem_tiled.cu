// v3: each block copies a 32x32 tile of A and of B into shared memory once, and
// all 1,024 threads reuse it.
//
// Per tile a block reads 2 * 32 * 32 floats from global memory and does
// 32 * 32 * 32 multiply-adds, so each loaded float is used 32 times. In v2
// every multiply-add issued its own two global reads.
#include "common.cuh"
#include "sgemm.h"

namespace lab {
namespace {

constexpr int kTile = 32;

__global__ void smem_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
  __shared__ float As[kTile][kTile];
  __shared__ float Bs[kTile][kTile];

  const int ty = threadIdx.y;
  const int tx = threadIdx.x;
  const int row = blockIdx.y * kTile + ty;
  const int col = blockIdx.x * kTile + tx;

  float sum = 0.0f;
  for (int k0 = 0; k0 < K; k0 += kTile) {
    // Each thread loads one element of each tile. Anything past the edge of
    // the matrix becomes zero and adds nothing to the sum.
    const int ka = k0 + tx;
    const int kb = k0 + ty;
    As[ty][tx] = (row < M && ka < K) ? A[row * K + ka] : 0.0f;
    Bs[ty][tx] = (kb < K && col < N) ? B[kb * N + col] : 0.0f;

    // Wait until the whole tile is loaded: a thread uses values other threads wrote.
    __syncthreads();

    for (int k = 0; k < kTile; ++k) {
      sum += As[ty][k] * Bs[k][tx];
    }

    // Wait until everyone is done reading. Without this, a fast thread would
    // overwrite the tile with the next one while a slow thread still needs it.
    __syncthreads();
  }

  if (row < M && col < N) C[row * N + col] = sum;
}

}  // namespace

void sgemm_v3_smem(const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream) {
  const dim3 block(kTile, kTile);
  const dim3 grid(ceil_div(N, kTile), ceil_div(M, kTile));
  smem_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
  CUDA_CHECK_LAUNCH();
}

}  // namespace lab

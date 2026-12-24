// v2: the same arithmetic as v1 with the two thread indices swapped.
//
// Now threadIdx.x picks the column. The 32 threads of a warp share one row, so
//   - A[row][k] is the same address for all of them (one read, broadcast), and
//   - B[k][col] and C[row][col] are 32 neighbouring floats, which the GPU
//     coalesces into a few cache lines instead of 32 separate requests.
#include "common.cuh"
#include "sgemm.h"

namespace lab {
namespace {

constexpr int kBlock = 32;

__global__ void coalesced_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= M || col >= N) return;

  float sum = 0.0f;
  for (int k = 0; k < K; ++k) {
    sum += A[row * K + k] * B[k * N + col];
  }
  C[row * N + col] = sum;
}

}  // namespace

void sgemm_v2_coalesced(const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream) {
  const dim3 block(kBlock, kBlock);
  const dim3 grid(ceil_div(N, kBlock), ceil_div(M, kBlock));
  coalesced_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
  CUDA_CHECK_LAUNCH();
}

}  // namespace lab

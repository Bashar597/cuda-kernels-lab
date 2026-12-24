// v4: each thread computes several outputs and keeps their sums in registers.
//
// v3 does two shared-memory reads per multiply-add. If a thread owns a TM x TN
// patch of C, then for each k it reads TM values of A and TN values of B and
// does TM * TN multiply-adds with them:
//   v3        1 x 1  ->  2 reads for  1 multiply-add
//   v4a       8 x 1  ->  9 reads for  8
//   v4b       8 x 8  -> 16 reads for 64
//
// A block covers a BM x BN patch of C and walks along K in steps of BK. The
// price is registers: v4b holds 64 running sums per thread, and more registers
// per thread means fewer warps fit on the GPU core at once (lower occupancy).
//
// The A tile is stored transposed, As[k][row]. The threads of a warp then read
// addresses TM floats apart, which land in different shared-memory banks. Stored
// as As[row][k] they would be TM * BK floats apart, a multiple of the 32 banks,
// and the reads would queue up behind each other.
#include "common.cuh"
#include "sgemm.h"

namespace lab {
namespace {

// Copies one BM x BK tile of A and one BK x BN tile of B into shared memory,
// splitting the elements evenly over the block's threads.
template <int BM, int BN, int BK>
__device__ __forceinline__ void load_tiles(const float* A, const float* B, float (&As)[BK][BM],
                                           float (&Bs)[BK][BN], int M, int N, int K, int row0,
                                           int col0, int k0, int tid, int threads) {
  for (int i = tid; i < BM * BK; i += threads) {
    const int r = i / BK;
    const int k = i % BK;
    As[k][r] = (row0 + r < M && k0 + k < K) ? A[(row0 + r) * K + k0 + k] : 0.0f;
  }
  for (int i = tid; i < BK * BN; i += threads) {
    const int k = i / BN;
    const int c = i % BN;
    Bs[k][c] = (k0 + k < K && col0 + c < N) ? B[(k0 + k) * N + col0 + c] : 0.0f;
  }
}

// blockDim must be (BN / TN, BM / TM). TN = 1 gives the 1D version.
template <int BM, int BN, int BK, int TM, int TN>
__global__ void register_tiled_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
  static_assert(BM % TM == 0 && BN % TN == 0, "thread patches must tile the block patch exactly");

  __shared__ float As[BK][BM];
  __shared__ float Bs[BK][BN];

  constexpr int kThreads = (BM / TM) * (BN / TN);
  const int tid = threadIdx.y * (BN / TN) + threadIdx.x;
  const int row0 = blockIdx.y * BM;       // top-left corner of the block's patch
  const int col0 = blockIdx.x * BN;
  const int my_row = threadIdx.y * TM;    // this thread's patch inside it
  const int my_col = threadIdx.x * TN;

  float sum[TM][TN] = {};

  for (int k0 = 0; k0 < K; k0 += BK) {
    load_tiles<BM, BN, BK>(A, B, As, Bs, M, N, K, row0, col0, k0, tid, kThreads);
    __syncthreads();

    for (int k = 0; k < BK; ++k) {
      float a[TM];
      float b[TN];
#pragma unroll
      for (int m = 0; m < TM; ++m) a[m] = As[k][my_row + m];
#pragma unroll
      for (int n = 0; n < TN; ++n) b[n] = Bs[k][my_col + n];
#pragma unroll
      for (int m = 0; m < TM; ++m) {
#pragma unroll
        for (int n = 0; n < TN; ++n) sum[m][n] += a[m] * b[n];
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int m = 0; m < TM; ++m) {
#pragma unroll
    for (int n = 0; n < TN; ++n) {
      const int r = row0 + my_row + m;
      const int c = col0 + my_col + n;
      if (r < M && c < N) C[r * N + c] = sum[m][n];
    }
  }
}

template <int BM, int BN, int BK, int TM, int TN>
void launch(const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream) {
  const dim3 block(BN / TN, BM / TM);
  const dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
  register_tiled_kernel<BM, BN, BK, TM, TN><<<grid, block, 0, stream>>>(A, B, C, M, N, K);
  CUDA_CHECK_LAUNCH();
}

}  // namespace

void sgemm_v4a_reg1d(const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream) {
  launch<64, 64, 16, 8, 1>(A, B, C, M, N, K, stream);  // 512 threads per block
}

void sgemm_v4b_b64x64x16_t8x8(const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream) {
  launch<64, 64, 16, 8, 8>(A, B, C, M, N, K, stream);  // 64 threads per block
}

void sgemm_v4b_b128x128x16_t8x8(const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream) {
  launch<128, 128, 16, 8, 8>(A, B, C, M, N, K, stream);  // 256 threads per block
}

void sgemm_v4b_b64x64x16_t4x4(const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream) {
  launch<64, 64, 16, 4, 4>(A, B, C, M, N, K, stream);  // 256 threads per block
}

}  // namespace lab

// FP32 matrix multiply: C = A * B, all row-major and densely packed.
// A is M x K, B is K x N, C is M x N. Every version takes the same arguments.
// Calls queue work on `stream` and return without waiting for it.
// M*K, K*N and M*N must each fit in an int.
#pragma once

#include <cuda_runtime.h>

#include <vector>

namespace lab {

using SgemmFn = void (*)(const float* A, const float* B, float* C, int M, int N, int K,
                         cudaStream_t stream);

void sgemm_v1_naive(const float*, const float*, float*, int M, int N, int K, cudaStream_t = 0);
void sgemm_v2_coalesced(const float*, const float*, float*, int M, int N, int K, cudaStream_t = 0);
void sgemm_v3_smem(const float*, const float*, float*, int M, int N, int K, cudaStream_t = 0);

// v4a: every thread computes a column of 8 outputs.
void sgemm_v4a_reg1d(const float*, const float*, float*, int M, int N, int K, cudaStream_t = 0);

// v4b: every thread computes a TM x TN patch of outputs. The suffix is
// b<block tile M>x<block tile N>x<block tile K>_t<TM>x<TN>.
void sgemm_v4b_b64x64x16_t8x8(const float*, const float*, float*, int M, int N, int K, cudaStream_t = 0);
void sgemm_v4b_b128x128x16_t8x8(const float*, const float*, float*, int M, int N, int K, cudaStream_t = 0);
void sgemm_v4b_b64x64x16_t4x4(const float*, const float*, float*, int M, int N, int K, cudaStream_t = 0);

struct SgemmVersion {
  const char* name;
  SgemmFn fn;
};

// Every version above, slowest idea first. Tests and benchmarks loop over this.
const std::vector<SgemmVersion>& sgemm_versions();

}  // namespace lab

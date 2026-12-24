// Softmax v1: read the row three times.
//   pass 1: m = max(x)
//   pass 2: s = sum(exp(x - m))
//   pass 3: out = exp(x - m) / s
// Subtracting the max keeps exp() from overflowing: exp(1000) is infinity in FP32.
//
// One warp (32 threads) handles one row. Thread t takes elements t, t + 32,
// t + 64, ... so the warp always reads 32 neighbouring floats.
#include "common.cuh"
#include "softmax.h"

#include <cfloat>

namespace lab {
namespace {

constexpr int kWarp = 32;
constexpr unsigned kAllThreads = 0xffffffffu;

__global__ void three_pass_kernel(const float* in, float* out, int cols) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const float* x = in + row * cols;
  float* y = out + row * cols;

  float max_val = -FLT_MAX;
  for (int i = lane; i < cols; i += kWarp) max_val = fmaxf(max_val, x[i]);
  // Butterfly reduction: swap with the thread 16 away, then 8, 4, 2, 1. After
  // five steps every thread holds the result for the whole row.
  for (int d = kWarp / 2; d > 0; d /= 2) {
    max_val = fmaxf(max_val, __shfl_xor_sync(kAllThreads, max_val, d));
  }

  float sum = 0.0f;
  for (int i = lane; i < cols; i += kWarp) sum += expf(x[i] - max_val);
  for (int d = kWarp / 2; d > 0; d /= 2) {
    sum += __shfl_xor_sync(kAllThreads, sum, d);
  }

  for (int i = lane; i < cols; i += kWarp) y[i] = expf(x[i] - max_val) / sum;
}

}  // namespace

void softmax_v1_three_pass(const float* in, float* out, int rows, int cols, cudaStream_t stream) {
  three_pass_kernel<<<rows, kWarp, 0, stream>>>(in, out, cols);
  CUDA_CHECK_LAUNCH();
}

}  // namespace lab

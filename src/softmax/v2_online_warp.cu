// Softmax v2 ("online"): find the max and the sum in the same pass.
//
// Each thread keeps (m, s), where s = sum(exp(x - m)) over what it has seen.
// When a bigger value x arrives, the old sum was measured against the wrong
// max. Since exp(v - x) = exp(v - m) * exp(m - x), one multiply by exp(m - x)
// corrects all of it. Two partial results combine by the same rule.
//
// The normalizer needs one read of the row instead of two. Writing the output
// still needs a second read, so v2 reads each row twice where v1 reads it three
// times. The layout is the same as v1 (one warp per row), so any difference in
// speed comes from the removed pass.
//
// Method: Milakov and Gimelshein, "Online normalizer calculation for softmax",
// https://arxiv.org/abs/1805.02867
#include "common.cuh"
#include "softmax.h"

#include <cfloat>

namespace lab {
namespace {

constexpr int kWarp = 32;
constexpr unsigned kAllThreads = 0xffffffffu;

__global__ void online_kernel(const float* in, float* out, int cols) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const float* x = in + row * cols;
  float* y = out + row * cols;

  // -FLT_MAX rather than -infinity, so that an input of -infinity (a masked
  // position in attention) gives exp(-inf) = 0 and not exp(-inf + inf) = NaN.
  float m = -FLT_MAX;
  float s = 0.0f;
  // A new max needs exp(m - v) and any other value needs exp(v - m). Both are
  // exp(-|v - m|), so one exp covers both cases. With an if/else holding one
  // exp each, a warp whose threads disagree runs both sides, one after the other.
  for (int i = lane; i < cols; i += kWarp) {
    const float v = x[i];
    const float e = expf(-fabsf(v - m));
    s = v > m ? s * e + 1.0f : s + e;
    m = fmaxf(m, v);
  }

  for (int d = kWarp / 2; d > 0; d /= 2) {
    const float other_m = __shfl_xor_sync(kAllThreads, m, d);
    const float other_s = __shfl_xor_sync(kAllThreads, s, d);
    const float new_m = fmaxf(m, other_m);
    s = s * expf(m - new_m) + other_s * expf(other_m - new_m);
    m = new_m;
  }

  for (int i = lane; i < cols; i += kWarp) y[i] = expf(x[i] - m) / s;
}

}  // namespace

void softmax_v2_online(const float* in, float* out, int rows, int cols, cudaStream_t stream) {
  online_kernel<<<rows, kWarp, 0, stream>>>(in, out, cols);
  CUDA_CHECK_LAUNCH();
}

}  // namespace lab

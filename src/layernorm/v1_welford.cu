// LayerNorm with Welford's one-pass mean and variance.
//
// The shortcut var = mean(x^2) - mean(x)^2 subtracts two large, nearly equal
// numbers when the mean is big, and FP32 loses most of the digits. Welford
// tracks the sum of squared distances from the running mean instead.
//
// One warp per row, as in softmax. Each thread ends with (count, mean, m2) for
// its share, and the shares are merged with shuffles.
#include "common.cuh"
#include "layernorm.h"

namespace lab {
namespace {

constexpr int kWarp = 32;
constexpr unsigned kAllThreads = 0xffffffffu;

__global__ void welford_kernel(const float* in, float* out, const float* scale, const float* shift,
                               int cols, float eps) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  const float* x = in + row * cols;
  float* y = out + row * cols;

  float count = 0.0f;
  float mean = 0.0f;
  float m2 = 0.0f;  // sum of squared distances from the mean
  for (int i = lane; i < cols; i += kWarp) {
    const float v = x[i];
    count += 1.0f;
    const float delta = v - mean;
    mean += delta / count;
    m2 += delta * (v - mean);
  }

  // Merging two groups: the means average by size, and m2 gains a term for the
  // distance between the two means.
  for (int d = kWarp / 2; d > 0; d /= 2) {
    const float other_count = __shfl_xor_sync(kAllThreads, count, d);
    const float other_mean = __shfl_xor_sync(kAllThreads, mean, d);
    const float other_m2 = __shfl_xor_sync(kAllThreads, m2, d);
    const float total = count + other_count;
    if (total > 0.0f) {  // both groups are empty when a row has fewer than 32 columns
      const float delta = other_mean - mean;
      const float share = other_count / total;
      m2 += other_m2 + delta * delta * count * share;
      mean += delta * share;
      count = total;
    }
  }

  const float inv_std = 1.0f / sqrtf(m2 / count + eps);
  for (int i = lane; i < cols; i += kWarp) {
    float v = (x[i] - mean) * inv_std;
    if (scale != nullptr) v *= scale[i];
    if (shift != nullptr) v += shift[i];
    y[i] = v;
  }
}

}  // namespace

void layernorm_v1_welford(const float* in, float* out, const float* scale, const float* shift,
                          int rows, int cols, float eps, cudaStream_t stream) {
  welford_kernel<<<rows, kWarp, 0, stream>>>(in, out, scale, shift, cols, eps);
  CUDA_CHECK_LAUNCH();
}

}  // namespace lab

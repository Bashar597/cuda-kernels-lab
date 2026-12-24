// LayerNorm over each row of a rows x cols FP32 matrix (row-major, dense):
//   out = (x - mean) / sqrt(variance + eps) * scale + shift
// `scale` and `shift` hold `cols` floats each; pass nullptr for 1 and 0.
// `in` and `out` may be the same pointer. rows * cols must fit in an int.
#pragma once

#include <cuda_runtime.h>

namespace lab {

void layernorm_v1_welford(const float* in, float* out, const float* scale, const float* shift,
                          int rows, int cols, float eps, cudaStream_t = 0);

}  // namespace lab

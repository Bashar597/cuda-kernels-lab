// Softmax over each row of a rows x cols FP32 matrix (row-major, dense).
// `in` and `out` may be the same pointer. rows * cols must fit in an int.
#pragma once

#include <cuda_runtime.h>

#include <vector>

namespace lab {

using SoftmaxFn = void (*)(const float* in, float* out, int rows, int cols, cudaStream_t stream);

void softmax_v1_three_pass(const float* in, float* out, int rows, int cols, cudaStream_t = 0);
void softmax_v2_online(const float* in, float* out, int rows, int cols, cudaStream_t = 0);

struct SoftmaxVersion {
  const char* name;
  SoftmaxFn fn;
  int row_reads;  // how many times the kernel reads each row
};

const std::vector<SoftmaxVersion>& softmax_versions();

}  // namespace lab

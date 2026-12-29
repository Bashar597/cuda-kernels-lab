// Runs every kernel once, for scripts/profile.py. A profiler repeats each launch
// several times by itself, so the usual warm-ups and repeats would only add noise.
#include "common.cuh"
#include "layernorm.h"
#include "sgemm.h"
#include "softmax.h"

#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

// Printed in launch order, so the script can match names to profiler rows.
void finish(const std::string& name) {
  CUDA_CHECK(cudaDeviceSynchronize());
  std::printf("kernel: %s\n", name.c_str());
}

}  // namespace

int main() {
  constexpr int n = 2048;
  constexpr size_t total = size_t(1) << 25;

  std::mt19937 rng(1);
  std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
  std::vector<float> host(total);
  for (float& x : host) x = uniform(rng);

  float* in = nullptr;
  float* out = nullptr;
  CUDA_CHECK(cudaMalloc(&in, total * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&out, total * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(in, host.data(), total * sizeof(float), cudaMemcpyHostToDevice));

  for (const lab::SgemmVersion& v : lab::sgemm_versions()) {
    v.fn(in, in + n * n, out, n, n, n, 0);
    finish(std::string("sgemm_") + v.name + "_n" + std::to_string(n));
  }
  for (int cols : {512, 8192}) {
    const int rows = int(total / cols);
    const std::string suffix = "_len" + std::to_string(cols);
    for (const lab::SoftmaxVersion& v : lab::softmax_versions()) {
      v.fn(in, out, rows, cols, 0);
      finish(std::string("softmax_") + v.name + suffix);
    }
    lab::layernorm_v1_welford(in, out, nullptr, nullptr, rows, cols, 1e-5f);
    finish("layernorm_v1_welford" + suffix);
  }

  CUDA_CHECK(cudaFree(in));
  CUDA_CHECK(cudaFree(out));
  return 0;
}

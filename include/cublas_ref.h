// cuBLAS as the reference matrix multiply, for tests and benchmarks.
#pragma once

#include <cublas_v2.h>

#include <stdexcept>
#include <string>

namespace lab {

inline void check_cublas(cublasStatus_t status, const char* what) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(what) + " failed: " + cublasGetStatusString(status));
  }
}

class CublasRef {
 public:
  CublasRef() { check_cublas(cublasCreate(&handle_), "cublasCreate"); }
  ~CublasRef() { cublasDestroy(handle_); }
  CublasRef(const CublasRef&) = delete;
  CublasRef& operator=(const CublasRef&) = delete;

  // Same arguments as our kernels: row-major C (MxN) = A (MxK) * B (KxN).
  //
  // cuBLAS reads memory as column-major, so it sees our A as its transpose
  // (K x M), and the same for B and C. Transposing C = A*B gives
  // C^T = B^T * A^T, so we pass B first, then A, and the sizes swap: the
  // result cuBLAS writes is N x M column-major, which is M x N row-major.
  void sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    const float one = 1.0f;
    const float zero = 0.0f;
    check_cublas(cublasSgemm(handle_, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, N, A, K, &zero, C, N),
                 "cublasSgemm");
  }

 private:
  cublasHandle_t handle_{};
};

}  // namespace lab

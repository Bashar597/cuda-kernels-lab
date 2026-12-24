// Correctness tests. Exit code 0 means every check passed.
//
// Small matrix multiplies are compared with a plain CPU triple loop, large ones
// with cuBLAS. Softmax and LayerNorm are compared with FP64 CPU versions.
// Every output buffer has guard values on both sides to catch stray writes.
#include "common.cuh"
#include "cublas_ref.h"
#include "layernorm.h"
#include "sgemm.h"
#include "softmax.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using lab::DeviceBuffer;

int g_failures = 0;
int g_checks = 0;

void report(bool ok, const std::string& name, const std::string& detail) {
  ++g_checks;
  if (!ok) ++g_failures;
  std::printf("[%s] %-55s %s\n", ok ? " ok " : "FAIL", name.c_str(), detail.c_str());
}

std::vector<float> random_floats(size_t count, unsigned seed, float lo = -1.0f, float hi = 1.0f) {
  std::mt19937 gen(seed);
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(count);
  for (float& x : v) x = dist(gen);
  return v;
}

// An output buffer with guard values before and after the part a kernel may write.
class GuardedOutput {
 public:
  explicit GuardedOutput(size_t count) : count_(count), buf_(std::vector<float>(count + 2 * kGuard, kMark)) {}
  float* get() const { return buf_.get() + kGuard; }

  // Returns the output; sets `intact` to false if a guard value changed.
  std::vector<float> read(bool& intact) const {
    const std::vector<float> all = buf_.to_host();
    intact = true;
    for (size_t i = 0; i < kGuard; ++i) {
      if (all[i] != kMark || all[kGuard + count_ + i] != kMark) intact = false;
    }
    return {all.begin() + kGuard, all.begin() + kGuard + count_};
  }

 private:
  static constexpr size_t kGuard = 256;
  static constexpr float kMark = -12345.0f;
  size_t count_;
  DeviceBuffer buf_;
};

// Largest absolute error divided by the largest expected value. Dividing each
// element by itself would blow up on sums that happen to cancel to almost zero.
double max_error(const std::vector<float>& got, const std::vector<float>& want) {
  double err = 0.0;
  double scale = 1e-30;
  for (size_t i = 0; i < want.size(); ++i) {
    if (!std::isfinite(got[i])) return std::numeric_limits<double>::infinity();
    err = std::max(err, std::fabs(double(got[i]) - double(want[i])));
    scale = std::max(scale, std::fabs(double(want[i])));
  }
  return err / scale;
}

void compare(const std::string& name, const GuardedOutput& out, const std::vector<float>& want, double tol) {
  bool intact = false;
  const std::vector<float> got = out.read(intact);
  const double err = max_error(got, want);
  char detail[96];
  std::snprintf(detail, sizeof detail, "error %.1e (limit %.0e)%s", err, tol,
                intact ? "" : "  WROTE OUT OF BOUNDS");
  report(err <= tol && intact, name, detail);
}

// ---------------------------------------------------------------- smoke tests

__global__ void vector_add_kernel(const float* a, const float* b, float* c, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

void test_vector_add() {
  const int n = 1000000;
  const std::vector<float> a = random_floats(n, 1);
  const std::vector<float> b = random_floats(n, 2);
  std::vector<float> want(n);
  for (int i = 0; i < n; ++i) want[i] = a[i] + b[i];

  const DeviceBuffer da(a), db(b);
  GuardedOutput out(n);
  vector_add_kernel<<<lab::ceil_div(n, 256), 256>>>(da.get(), db.get(), out.get(), n);
  CUDA_CHECK_LAUNCH();
  compare("vector add, 1,000,000 elements", out, want, 0.0);
}

// A block may hold at most 1,024 threads. Asking for 2,000 must be reported.
void test_error_macro() {
  bool caught = false;
  try {
    vector_add_kernel<<<1, 2000>>>(nullptr, nullptr, nullptr, 0);
    CUDA_CHECK_LAUNCH();
  } catch (const std::exception&) {
    caught = true;
  }
  report(caught, "error macro catches 2,000 threads per block", "");
}

// ------------------------------------------------------------ matrix multiply

std::vector<float> cpu_matmul(const std::vector<float>& A, const std::vector<float>& B, int M, int N, int K) {
  std::vector<float> C(size_t(M) * N);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      double sum = 0.0;
      for (int k = 0; k < K; ++k) sum += double(A[size_t(m) * K + k]) * B[size_t(k) * N + n];
      C[size_t(m) * N + n] = float(sum);
    }
  }
  return C;
}

struct Shape {
  int M, N, K;
};

void test_sgemm(lab::CublasRef& cublas, const Shape& s, bool against_cpu) {
  const std::vector<float> A = random_floats(size_t(s.M) * s.K, 3);
  const std::vector<float> B = random_floats(size_t(s.K) * s.N, 4);
  const DeviceBuffer dA(A), dB(B);
  const size_t out_count = size_t(s.M) * s.N;
  const std::string shape =
      " " + std::to_string(s.M) + "x" + std::to_string(s.N) + " K=" + std::to_string(s.K);

  GuardedOutput ref(out_count);
  cublas.sgemm(dA.get(), dB.get(), ref.get(), s.M, s.N, s.K);

  std::vector<float> want;
  if (against_cpu) {
    want = cpu_matmul(A, B, s.M, s.N, s.K);
    compare("cuBLAS" + shape + " vs CPU", ref, want, 1e-5);  // checks our argument swap
  } else {
    bool intact = false;
    want = ref.read(intact);
  }

  for (const lab::SgemmVersion& v : lab::sgemm_versions()) {
    GuardedOutput out(out_count);
    v.fn(dA.get(), dB.get(), out.get(), s.M, s.N, s.K, 0);
    compare(v.name + shape + (against_cpu ? " vs CPU" : " vs cuBLAS"), out, want, 1e-5);
  }
}

// -------------------------------------------------------------------- softmax

std::vector<float> cpu_softmax(const std::vector<float>& x, int rows, int cols) {
  std::vector<float> y(x.size());
  for (int r = 0; r < rows; ++r) {
    const float* in = x.data() + size_t(r) * cols;
    const double m = *std::max_element(in, in + cols);
    double sum = 0.0;
    for (int c = 0; c < cols; ++c) sum += std::exp(in[c] - m);
    for (int c = 0; c < cols; ++c) y[size_t(r) * cols + c] = float(std::exp(in[c] - m) / sum);
  }
  return y;
}

void test_softmax(const std::string& label, const std::vector<float>& x, int rows, int cols) {
  const std::vector<float> want = cpu_softmax(x, rows, cols);
  const DeviceBuffer dx(x);
  for (const lab::SoftmaxVersion& v : lab::softmax_versions()) {
    GuardedOutput out(x.size());
    v.fn(dx.get(), out.get(), rows, cols, 0);
    compare(std::string("softmax ") + v.name + " " + label, out, want, 1e-5);
  }
}

void test_softmax_all() {
  const int rows = 50;
  for (int cols : {1, 7, 32, 33, 128, 1000, 4096, 8192}) {
    test_softmax("cols=" + std::to_string(cols), random_floats(size_t(rows) * cols, 5, -5.0f, 5.0f), rows, cols);
  }

  // exp(1000) overflows FP32, so these rows break a softmax that skips the max.
  test_softmax("values near 1000", random_floats(size_t(rows) * 512, 6, 990.0f, 1000.0f), rows, 512);
  test_softmax("values near -1000", random_floats(size_t(rows) * 512, 7, -1000.0f, -990.0f), rows, 512);

  // Rising values make the running max change at every step of v2.
  std::vector<float> rising(size_t(rows) * 512);
  for (size_t i = 0; i < rising.size(); ++i) rising[i] = 0.05f * float(i % 512);
  test_softmax("rising values", rising, rows, 512);

  // Attention masks set positions to -infinity; they must come out as exactly 0.
  std::vector<float> masked = random_floats(size_t(rows) * 512, 8);
  for (size_t i = 0; i < masked.size(); ++i) {
    if (i % 512 >= 100 || i % 3 == 0) masked[i] = -std::numeric_limits<float>::infinity();
  }
  test_softmax("masked with -inf", masked, rows, 512);
}

// ------------------------------------------------------------------ LayerNorm

std::vector<float> cpu_layernorm(const std::vector<float>& x, const std::vector<float>& scale,
                                 const std::vector<float>& shift, int rows, int cols, double eps) {
  std::vector<float> y(x.size());
  for (int r = 0; r < rows; ++r) {
    const float* in = x.data() + size_t(r) * cols;
    double mean = 0.0;
    for (int c = 0; c < cols; ++c) mean += in[c];
    mean /= cols;
    double var = 0.0;
    for (int c = 0; c < cols; ++c) var += (in[c] - mean) * (in[c] - mean);
    var /= cols;
    for (int c = 0; c < cols; ++c) {
      double v = (in[c] - mean) / std::sqrt(var + eps);
      if (!scale.empty()) v = v * scale[c] + shift[c];
      y[size_t(r) * cols + c] = float(v);
    }
  }
  return y;
}

void test_layernorm(const std::string& label, const std::vector<float>& x, int rows, int cols, bool affine,
                    double tol) {
  const float eps = 1e-5f;
  const std::vector<float> scale = affine ? random_floats(cols, 9, 0.5f, 2.0f) : std::vector<float>{};
  const std::vector<float> shift = affine ? random_floats(cols, 10) : std::vector<float>{};
  const std::vector<float> want = cpu_layernorm(x, scale, shift, rows, cols, eps);

  const DeviceBuffer dx(x);
  const DeviceBuffer dscale(affine ? scale : std::vector<float>{1.0f});
  const DeviceBuffer dshift(affine ? shift : std::vector<float>{0.0f});
  GuardedOutput out(x.size());
  lab::layernorm_v1_welford(dx.get(), out.get(), affine ? dscale.get() : nullptr,
                            affine ? dshift.get() : nullptr, rows, cols, eps);
  compare("layernorm " + label, out, want, tol);
}

void test_layernorm_all() {
  const int rows = 50;
  for (int cols : {2, 7, 32, 33, 768, 1000, 8192}) {
    const std::vector<float> x = random_floats(size_t(rows) * cols, 11, -3.0f, 3.0f);
    test_layernorm("cols=" + std::to_string(cols), x, rows, cols, false, 1e-4);
    test_layernorm("cols=" + std::to_string(cols) + " scale+shift", x, rows, cols, true, 1e-4);
  }
  // A mean far from zero: mean(x^2) - mean(x)^2 in FP32 would return noise here.
  test_layernorm("mean near 10,000", random_floats(size_t(rows) * 768, 12, 9999.0f, 10001.0f), rows, 768, false,
                 5e-3);
  // A constant row has zero variance; eps keeps the division finite.
  test_layernorm("constant rows", std::vector<float>(size_t(rows) * 768, 3.0f), rows, 768, false, 1e-4);
}

}  // namespace

int main() {
  try {
    test_vector_add();
    test_error_macro();

    lab::CublasRef cublas;
    const std::vector<Shape> small = {{1, 1, 1},       {4, 4, 4},     {64, 64, 64}, {100, 100, 100},
                                      {257, 257, 257}, {33, 130, 17}, {130, 33, 65}};
    const std::vector<Shape> large = {{1000, 1000, 1000}, {513, 1025, 300}, {2048, 2048, 2048}};
    for (const Shape& s : small) test_sgemm(cublas, s, true);
    for (const Shape& s : large) test_sgemm(cublas, s, false);

    test_softmax_all();
    test_layernorm_all();
  } catch (const std::exception& e) {
    std::printf("[FAIL] stopped by an error: %s\n", e.what());
    return 1;
  }
  std::printf("\n%d of %d checks passed\n", g_checks - g_failures, g_checks);
  return g_failures == 0 ? 0 : 1;
}

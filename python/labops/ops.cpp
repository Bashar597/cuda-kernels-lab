// Registers the kernels with PyTorch as torch.ops.labops.*
//
// The kernels want dense row-major FP32 memory, so each operator checks its
// inputs, makes them contiguous, allocates the output through PyTorch and
// launches on PyTorch's current CUDA stream. Using that stream keeps our work
// in order with the operators before and after it.
#include "layernorm.h"
#include "sgemm.h"
#include "softmax.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <limits>
#include <string>

namespace {

constexpr int64_t kMaxElements = std::numeric_limits<int>::max();

void check_input(const at::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be on a CUDA device");
  TORCH_CHECK(t.scalar_type() == at::kFloat, name, " must be float32, got ", t.scalar_type());
  TORCH_CHECK(t.numel() <= kMaxElements, name, " is too large: these kernels use 32-bit indices");
}

// Picks the faster v4b setting for an M x N result, from timings on a T4.
//
// 128x128 blocks load less data per multiply-add, so they win once there are
// enough of them to keep the GPU's cores busy (a T4 has 40). A small result
// makes too few, and a side shorter than 128 leaves part of every block idle.
// Smaller blocks with 4x4 patches spread that work over more cores and threads.
const char* pick_matmul_version(int64_t M, int64_t N) {
  constexpr int64_t kBlock = 128;
  constexpr int64_t kEnoughBlocks = 32;
  const bool fills_blocks = M >= kBlock && N >= kBlock;
  const bool enough_blocks = M * N >= kEnoughBlocks * kBlock * kBlock;
  return fills_blocks && enough_blocks ? "v4b_b128x128x16_t8x8" : "v4b_b64x64x16_t4x4";
}

at::Tensor matmul(const at::Tensor& a, const at::Tensor& b, const std::string& version) {
  check_input(a, "a");
  check_input(b, "b");
  TORCH_CHECK(a.device() == b.device(), "a and b must be on the same device");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "a and b must be 2D");
  TORCH_CHECK(a.size(1) == b.size(0), "shapes do not line up: ", a.sizes(), " and ", b.sizes());
  const int64_t M = a.size(0), K = a.size(1), N = b.size(1);
  TORCH_CHECK(N == 0 || M <= kMaxElements / N, "the result is too large: these kernels use 32-bit indices");

  const std::string name = version == "auto" ? pick_matmul_version(M, N) : version;
  lab::SgemmFn fn = nullptr;
  for (const lab::SgemmVersion& v : lab::sgemm_versions()) {
    if (name == v.name) fn = v.fn;
  }
  TORCH_CHECK(fn != nullptr, "unknown matmul version: ", version);

  if (M == 0 || N == 0 || K == 0) return at::zeros({M, N}, a.options());

  const c10::cuda::CUDAGuard device_guard(a.device());
  const at::Tensor a_dense = a.contiguous();
  const at::Tensor b_dense = b.contiguous();
  at::Tensor out = at::empty({M, N}, a.options());
  fn(a_dense.const_data_ptr<float>(), b_dense.const_data_ptr<float>(), out.mutable_data_ptr<float>(), int(M),
     int(N), int(K), c10::cuda::getCurrentCUDAStream());
  return out;
}

at::Tensor softmax(const at::Tensor& x, const std::string& version) {
  check_input(x, "x");
  TORCH_CHECK(x.dim() >= 1, "x needs at least one dimension");

  lab::SoftmaxFn fn = nullptr;
  for (const lab::SoftmaxVersion& v : lab::softmax_versions()) {
    if (version == v.name) fn = v.fn;
  }
  TORCH_CHECK(fn != nullptr, "unknown softmax version: ", version);

  if (x.numel() == 0) return at::empty(x.sizes(), x.options());

  const c10::cuda::CUDAGuard device_guard(x.device());
  const at::Tensor x_dense = x.contiguous();
  at::Tensor out = at::empty(x.sizes(), x.options());
  const int64_t cols = x.size(-1);
  fn(x_dense.const_data_ptr<float>(), out.mutable_data_ptr<float>(), int(x.numel() / cols), int(cols),
     c10::cuda::getCurrentCUDAStream());
  return out;
}

at::Tensor layernorm(const at::Tensor& x, const std::optional<at::Tensor>& weight,
                     const std::optional<at::Tensor>& bias, double eps) {
  check_input(x, "x");
  TORCH_CHECK(x.dim() >= 1, "x needs at least one dimension");
  const int64_t cols = x.size(-1);

  const auto prepare = [&](const std::optional<at::Tensor>& t, const char* name) {
    if (!t.has_value()) return at::Tensor();
    check_input(*t, name);
    TORCH_CHECK(t->device() == x.device(), name, " must be on the same device as x");
    TORCH_CHECK(t->dim() == 1 && t->size(0) == cols, name, " must have shape [", cols, "]");
    return t->contiguous();
  };
  const at::Tensor scale = prepare(weight, "weight");
  const at::Tensor shift = prepare(bias, "bias");

  if (x.numel() == 0) return at::empty(x.sizes(), x.options());

  const c10::cuda::CUDAGuard device_guard(x.device());
  const at::Tensor x_dense = x.contiguous();
  at::Tensor out = at::empty(x.sizes(), x.options());
  lab::layernorm_v1_welford(x_dense.const_data_ptr<float>(), out.mutable_data_ptr<float>(),
                            scale.defined() ? scale.const_data_ptr<float>() : nullptr,
                            shift.defined() ? shift.const_data_ptr<float>() : nullptr, int(x.numel() / cols),
                            int(cols), float(eps), c10::cuda::getCurrentCUDAStream());
  return out;
}

}  // namespace

TORCH_LIBRARY(labops, m) {
  m.def("matmul(Tensor a, Tensor b, str version) -> Tensor");
  m.def("softmax(Tensor x, str version) -> Tensor");
  m.def("layernorm(Tensor x, Tensor? weight, Tensor? bias, float eps) -> Tensor");
}

TORCH_LIBRARY_IMPL(labops, CUDA, m) {
  m.impl("matmul", &matmul);
  m.impl("softmax", &softmax);
  m.impl("layernorm", &layernorm);
}

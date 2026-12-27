// Times every kernel and writes one CSV per operation.
//
//   ./bench [output_dir] [--quick]
//
// Each number is the median of 20 timed runs after 3 warm-up runs.
// --quick uses small sizes and 3 runs, to check that everything works.
#include "common.cuh"
#include "cublas_ref.h"
#include "layernorm.h"
#include "sgemm.h"
#include "softmax.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

using lab::DeviceBuffer;

constexpr double kPeakBandwidthGBs = 320.0;  // T4 data sheet

struct Settings {
  std::string out_dir = "results";
  int warmups = 3;
  int runs = 20;
  bool quick = false;
};

double median_ms(const Settings& cfg, const std::function<void()>& work) {
  lab::GpuTimer timer;
  for (int i = 0; i < cfg.warmups; ++i) work();
  std::vector<float> ms;
  for (int i = 0; i < cfg.runs; ++i) {
    timer.start();
    work();
    ms.push_back(timer.stop_ms());
  }
  std::sort(ms.begin(), ms.end());
  const size_t mid = ms.size() / 2;
  return ms.size() % 2 ? ms[mid] : 0.5 * (ms[mid - 1] + ms[mid]);
}

std::vector<float> random_floats(size_t count, unsigned seed) {
  std::minstd_rand gen(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> v(count);
  for (float& x : v) x = dist(gen);
  return v;
}

std::ofstream open_csv(const Settings& cfg, const std::string& name, const std::string& header) {
  const std::string path = cfg.out_dir + "/" + name;
  std::ofstream csv(path);
  if (!csv) throw std::runtime_error("cannot write " + path + " (does the folder exist?)");
  csv << header << "\n";
  return csv;
}

void bench_sgemm(const Settings& cfg) {
  std::ofstream csv = open_csv(cfg, "sgemm.csv", "kernel,size,median_ms,gflops,pct_of_cublas");
  lab::CublasRef cublas;
  const std::vector<int> sizes = cfg.quick ? std::vector<int>{256, 512} : std::vector<int>{512, 1024, 2048, 4096};

  for (int n : sizes) {
    const DeviceBuffer A(random_floats(size_t(n) * n, 1));
    const DeviceBuffer B(random_floats(size_t(n) * n, 2));
    const DeviceBuffer C(size_t(n) * n);
    const double flops = 2.0 * n * n * n;  // one multiply and one add per (m, n, k)
    double cublas_ms = 0.0;

    auto record = [&](const std::string& name, double ms) {
      const double gflops = flops / (ms * 1e-3) / 1e9;
      const double pct = 100.0 * cublas_ms / ms;
      std::printf("sgemm %-22s n=%-5d %10.3f ms %8.0f GFLOPS %6.1f%% of cuBLAS\n", name.c_str(), n, ms, gflops, pct);
      csv << name << "," << n << "," << ms << "," << gflops << "," << pct << std::endl;
    };

    cublas_ms = median_ms(cfg, [&] { cublas.sgemm(A.get(), B.get(), C.get(), n, n, n); });
    record("cublas", cublas_ms);
    for (const lab::SgemmVersion& v : lab::sgemm_versions()) {
      record(v.name, median_ms(cfg, [&] { v.fn(A.get(), B.get(), C.get(), n, n, n, 0); }));
    }
  }
}

// Softmax and LayerNorm are limited by memory, so they are scored in GB/s.
// The headline number counts each input float read once and each output float
// written once. Counting v1's repeated reads as useful work would reward it for
// being wasteful. The traffic column does include repeated reads.
void bench_row_kernels(const Settings& cfg) {
  std::ofstream csv = open_csv(cfg, "row_kernels.csv", "kernel,rows,cols,median_ms,gb_per_s,pct_of_peak,traffic_gb_per_s");
  const size_t total = cfg.quick ? size_t(1) << 20 : size_t(1) << 25;
  const DeviceBuffer in(random_floats(total, 3));
  const DeviceBuffer out(total);

  auto record = [&](const std::string& name, int rows, int cols, int row_reads, double ms) {
    const double bytes = double(rows) * cols * sizeof(float);
    const double gbs = 2.0 * bytes / (ms * 1e-3) / 1e9;
    const double traffic = (row_reads + 1) * bytes / (ms * 1e-3) / 1e9;
    std::printf("%-26s %7d x %-5d %9.3f ms %7.1f GB/s %5.1f%% of peak\n", name.c_str(), rows, cols, ms, gbs,
                100.0 * gbs / kPeakBandwidthGBs);
    csv << name << "," << rows << "," << cols << "," << ms << "," << gbs << "," << 100.0 * gbs / kPeakBandwidthGBs
        << "," << traffic << std::endl;
  };

  // The practical ceiling: a plain copy on the GPU, one read and one write per float.
  const double copy_ms = median_ms(cfg, [&] {
    CUDA_CHECK(cudaMemcpyAsync(out.get(), in.get(), total * sizeof(float), cudaMemcpyDeviceToDevice, 0));
  });
  record("gpu_memcpy", 1, int(total), 1, copy_ms);

  for (int cols : {128, 512, 2048, 8192}) {
    const int rows = int(total / cols);
    for (const lab::SoftmaxVersion& v : lab::softmax_versions()) {
      record(std::string("softmax_") + v.name, rows, cols, v.row_reads,
             median_ms(cfg, [&] { v.fn(in.get(), out.get(), rows, cols, 0); }));
    }
    const DeviceBuffer scale(random_floats(cols, 4));
    const DeviceBuffer shift(random_floats(cols, 5));
    record("layernorm_v1_welford", rows, cols, 2, median_ms(cfg, [&] {
             lab::layernorm_v1_welford(in.get(), out.get(), scale.get(), shift.get(), rows, cols, 1e-5f);
           }));
  }
}

}  // namespace

int main(int argc, char** argv) {
  Settings cfg;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--quick") == 0) {
      cfg.quick = true;
      cfg.warmups = 1;
      cfg.runs = 3;
    } else {
      cfg.out_dir = argv[i];
    }
  }
  try {
    // Row kernels first: the long matrix multiplies heat the GPU, which can
    // lower its clock and make whatever runs after them look slower.
    bench_row_kernels(cfg);
    bench_sgemm(cfg);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "benchmark stopped: %s\n", e.what());
    return 1;
  }
  return 0;
}

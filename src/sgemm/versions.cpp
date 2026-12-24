#include "sgemm.h"

namespace lab {

const std::vector<SgemmVersion>& sgemm_versions() {
  static const std::vector<SgemmVersion> versions = {
      {"v1_naive", sgemm_v1_naive},
  };
  return versions;
}

}  // namespace lab

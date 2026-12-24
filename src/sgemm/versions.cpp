#include "sgemm.h"

namespace lab {

const std::vector<SgemmVersion>& sgemm_versions() {
  static const std::vector<SgemmVersion> versions = {
      {"v1_naive", sgemm_v1_naive},
      {"v2_coalesced", sgemm_v2_coalesced},
      {"v3_smem", sgemm_v3_smem},
  };
  return versions;
}

}  // namespace lab

#include "sgemm.h"

namespace lab {

const std::vector<SgemmVersion>& sgemm_versions() {
  static const std::vector<SgemmVersion> versions = {
      {"v1_naive", sgemm_v1_naive},
      {"v2_coalesced", sgemm_v2_coalesced},
      {"v3_smem", sgemm_v3_smem},
      {"v4a_reg1d", sgemm_v4a_reg1d},
      {"v4b_b64x64x16_t8x8", sgemm_v4b_b64x64x16_t8x8},
      {"v4b_b128x128x16_t8x8", sgemm_v4b_b128x128x16_t8x8},
      {"v4b_b64x64x16_t4x4", sgemm_v4b_b64x64x16_t4x4},
  };
  return versions;
}

}  // namespace lab

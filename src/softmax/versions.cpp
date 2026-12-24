#include "softmax.h"

namespace lab {

const std::vector<SoftmaxVersion>& softmax_versions() {
  static const std::vector<SoftmaxVersion> versions = {
      {"v1_three_pass", softmax_v1_three_pass, 3},
      {"v2_online", softmax_v2_online, 2},
  };
  return versions;
}

}  // namespace lab

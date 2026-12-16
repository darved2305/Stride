#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace stride::sampling {

struct KeptWeight {
    std::size_t tokens;
    double total;
};

std::size_t largest_id(std::span<const float> logits);
std::vector<std::int64_t> ranked_ids(std::span<const float> logits, std::size_t count);
KeptWeight kept_weight(std::span<const float> logits, double temperature, double min_p);

}

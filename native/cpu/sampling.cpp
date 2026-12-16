#include "stride/sampling.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace stride::sampling {

namespace {

constexpr std::size_t kBlock = 64;
constexpr std::size_t kPoolGrowth = 4;

double exp_of_nonpositive(double x) {
    constexpr double kSmallest = -700.0;
    constexpr double kRoundingShift = 0x1.8p52;
    constexpr double kLog2High = 0x1.62e42fefa0000p-1;
    constexpr double kLog2Low = 0x1.cf79abc9e3b3ap-40;
    constexpr std::array kCoefficients{
        1.0 / 6227020800.0, 1.0 / 479001600.0, 1.0 / 39916800.0, 1.0 / 3628800.0, 1.0 / 362880.0,
        1.0 / 40320.0,      1.0 / 5040.0,      1.0 / 720.0,      1.0 / 120.0,     1.0 / 24.0,
        1.0 / 6.0,          0.5,               1.0,              1.0};
    const double clamped = x > kSmallest ? x : kSmallest;
    const double shifted = clamped * 0x1.71547652b82fep0 + kRoundingShift;
    const double exponent = shifted - kRoundingShift;
    const double remainder = (clamped - exponent * kLog2High) - exponent * kLog2Low;
    double result = kCoefficients[0];
    for (std::size_t index = 1; index < kCoefficients.size(); ++index) {
        result = result * remainder + kCoefficients[index];
    }
    return result * std::bit_cast<double>((std::bit_cast<std::uint64_t>(shifted) + 1023) << 52);
}

float largest_value(std::span<const float> logits) {
    std::array<float, kBlock> largest;
    largest.fill(-std::numeric_limits<float>::infinity());
    const std::size_t whole = logits.size() - logits.size() % kBlock;
    for (std::size_t start = 0; start < whole; start += kBlock) {
        const float* values = logits.data() + start;
        for (std::size_t lane = 0; lane < kBlock; ++lane) {
            largest[lane] = values[lane] > largest[lane] ? values[lane] : largest[lane];
        }
    }
    float result = *std::max_element(largest.begin(), largest.end());
    for (const float value : logits.subspan(whole)) {
        result = value > result ? value : result;
    }
    return result;
}

template <typename Condition>
bool any_in_block(std::span<const float> logits, std::size_t start, Condition condition) {
    const std::size_t length = std::min(kBlock, logits.size() - start);
    const float* values = logits.data() + start;
    int found = 0;
    for (std::size_t index = 0; index < length; ++index) {
        found |= static_cast<int>(condition(values[index]));
    }
    return found != 0;
}

bool contains_nan(std::span<const float> logits) {
    int found = 0;
    for (const float value : logits) {
        found |= static_cast<int>(value != value);
    }
    return found != 0;
}

void require_numbers(std::span<const float> logits) {
    if (logits.empty() || contains_nan(logits)) {
        throw std::invalid_argument("logits must be numbers");
    }
}

}

std::size_t largest_id(std::span<const float> logits) {
    require_numbers(logits);
    const float largest = largest_value(logits);
    std::size_t start = 0;
    while (!any_in_block(logits, start, [&](float value) { return value == largest; })) {
        start += kBlock;
    }
    const auto first = logits.begin() + static_cast<std::ptrdiff_t>(start);
    return static_cast<std::size_t>(std::find(first, logits.end(), largest) - logits.begin());
}

std::vector<std::int64_t> ranked_ids(std::span<const float> logits, std::size_t count) {
    require_numbers(logits);
    const auto ranks_before = [&](std::int64_t first, std::int64_t second) {
        const float a = logits[static_cast<std::size_t>(first)];
        const float b = logits[static_cast<std::size_t>(second)];
        return a != b ? a > b : first < second;
    };
    count = std::min(count, logits.size());
    std::vector<std::int64_t> ids(count);
    if (count == 0) {
        return ids;
    }
    std::iota(ids.begin(), ids.end(), std::int64_t{0});
    const std::size_t most_pooled = kPoolGrowth * std::max(count, kBlock);
    ids.reserve(std::min(most_pooled + kBlock, logits.size()));
    float edge = logits[static_cast<std::size_t>(
        *std::max_element(ids.begin(), ids.end(), ranks_before))];
    const auto keep_best = [&] {
        const auto last = ids.begin() + static_cast<std::ptrdiff_t>(count - 1);
        std::nth_element(ids.begin(), last, ids.end(), ranks_before);
        edge = logits[static_cast<std::size_t>(*last)];
        ids.resize(count);
    };
    for (std::size_t start = count; start < logits.size(); start += kBlock) {
        const std::size_t length = std::min(kBlock, logits.size() - start);
        const float* values = logits.data() + start;
        if (!any_in_block(logits, start, [&](float value) { return value > edge; })) {
            continue;
        }
        for (std::size_t index = 0; index < length; ++index) {
            if (values[index] > edge) {
                ids.push_back(static_cast<std::int64_t>(start + index));
            }
        }
        if (ids.size() > most_pooled) {
            keep_best();
        }
    }
    keep_best();
    std::sort(ids.begin(), ids.end(), ranks_before);
    return ids;
}

KeptWeight kept_weight(std::span<const float> logits, double temperature, double min_p) {
    require_numbers(logits);
    if (!(temperature > 0)) {
        throw std::invalid_argument("temperature must be positive");
    }
    const double largest = static_cast<double>(largest_value(logits)) / temperature;
    if (!std::isfinite(largest)) {
        throw std::invalid_argument("the largest logit must be finite");
    }
    double total = 0;
    std::uint64_t tokens = 0;
    for (std::size_t first = 0; first < logits.size(); first += kBlock * kBlock) {
        const auto group = logits.subspan(first, std::min(kBlock * kBlock, logits.size() - first));
        std::array<double, kBlock> weights;
        std::array<double, kBlock> totals{};
        std::array<std::uint64_t, kBlock> kept{};
        for (std::size_t start = 0; start < group.size(); start += kBlock) {
            const std::size_t length = std::min(kBlock, group.size() - start);
            const float* values = group.data() + start;
            for (std::size_t lane = 0; lane < length; ++lane) {
                weights[lane] =
                    exp_of_nonpositive(static_cast<double>(values[lane]) / temperature - largest);
            }
            for (std::size_t lane = 0; lane < length; ++lane) {
                totals[lane] += weights[lane] >= min_p ? weights[lane] : 0.0;
                kept[lane] += static_cast<std::uint64_t>(weights[lane] >= min_p);
            }
        }
        total += std::accumulate(totals.begin(), totals.end(), 0.0);
        tokens = std::accumulate(kept.begin(), kept.end(), tokens);
    }
    return {static_cast<std::size_t>(tokens), total};
}

}

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <source_location>
#include <stdexcept>
#include <vector>

#include "stride/sampling.hpp"

namespace {

void check(bool condition, std::source_location where = std::source_location::current()) {
    if (!condition) {
        std::fprintf(stderr, "check failed at %s:%u\n", where.file_name(), where.line());
        std::exit(1);
    }
}

std::vector<float> random_logits(std::mt19937& generator, std::size_t size, int levels) {
    std::normal_distribution<float> normal(0, 4);
    std::vector<float> logits(size);
    for (float& logit : logits) {
        logit = normal(generator);
        if (levels > 0) {
            logit = std::round(logit * static_cast<float>(levels) / 8);
        }
    }
    if (generator() % 3 == 0) {
        logits[generator() % size] = -std::numeric_limits<float>::infinity();
    }
    return logits;
}

void check_row(const std::vector<float>& logits, std::size_t count) {
    std::vector<std::int64_t> expected(logits.size());
    std::iota(expected.begin(), expected.end(), std::int64_t{0});
    std::stable_sort(expected.begin(), expected.end(), [&](std::int64_t a, std::int64_t b) {
        return logits[static_cast<std::size_t>(a)] > logits[static_cast<std::size_t>(b)];
    });
    check(stride::sampling::largest_id(logits) == static_cast<std::size_t>(expected[0]));
    expected.resize(std::min(count, expected.size()));
    check(stride::sampling::ranked_ids(logits, count) == expected);

    const double largest = *std::max_element(logits.begin(), logits.end());
    if (std::isinf(largest)) {
        return;
    }
    for (const double min_p : {0.0, 0.05, 1.0}) {
        double total = 0;
        std::size_t tokens = 0;
        for (const float logit : logits) {
            const double weight = std::exp(static_cast<double>(logit) / 0.7 - largest / 0.7);
            if (weight >= min_p) {
                total += weight;
                ++tokens;
            }
        }
        const auto kept = stride::sampling::kept_weight(logits, 0.7, min_p);
        check(kept.tokens == tokens && std::fabs(kept.total - total) <= 1e-13 * total);
    }
}

}

int main() {
    std::mt19937 generator(20261216);
    for (int trial = 0; trial < 3000; ++trial) {
        const std::size_t size = 1 + generator() % 700;
        const auto logits = random_logits(generator, size, trial % 4);
        check_row(logits, generator() % (size + 3));
    }
    std::vector<float> ramp(5000);
    std::iota(ramp.begin(), ramp.end(), 0.0F);
    for (const std::size_t count : {1U, 63U, 64U, 65U, 300U, 4999U, 5000U, 6000U}) {
        check_row(ramp, count);
        check_row({ramp.rbegin(), ramp.rend()}, count);
    }
    ramp[4999] = std::numeric_limits<float>::quiet_NaN();
    try {
        stride::sampling::ranked_ids(ramp, 3);
        check(false);
    } catch (const std::invalid_argument&) {
        std::puts("sampling tests passed");
    }
}

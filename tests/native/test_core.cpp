#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <source_location>
#include <thread>
#include <vector>

#include "stride/model.hpp"

namespace {

using stride::ConstMatrix;
using stride::Matrix;
using stride::cpu::Kernels;

void check(bool condition, std::source_location where = std::source_location::current()) {
    if (!condition) {
        std::fprintf(stderr, "check failed at %s:%u\n", where.file_name(), where.line());
        std::exit(1);
    }
}

template <typename Error, typename Operation>
void check_throws(Operation operation,
                  std::source_location where = std::source_location::current()) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    check(false, where);
}

std::vector<float> random_values(std::mt19937& generator, std::size_t count, float scale = 1) {
    std::normal_distribution<float> normal(0, scale);
    std::vector<float> values(count);
    for (float& value : values) {
        value = normal(generator);
    }
    return values;
}

std::size_t random_extent(std::mt19937& generator, std::size_t largest) {
    return std::uniform_int_distribution<std::size_t>(1, largest)(generator);
}

void check_close(std::span<const float> actual, std::span<const float> expected,
                 std::source_location where = std::source_location::current()) {
    check(actual.size() == expected.size(), where);
    for (std::size_t i = 0; i < actual.size(); ++i) {
        check(std::fabs(actual[i] - expected[i]) <= 1e-5F + 1e-4F * std::fabs(expected[i]), where);
    }
}

void test_views() {
    std::vector<float> storage(24);
    for (std::size_t i = 0; i < storage.size(); ++i) {
        storage[i] = static_cast<float>(i);
    }
    const stride::TensorView<float, 3> tensor(storage, {2, 3, 4});
    check(tensor.stride(0) == 12 && tensor.stride(1) == 4 && tensor.stride(2) == 1);
    check(tensor.data()[tensor.stride(0) + 2 * tensor.stride(1) + 3] == 23);
    const Matrix matrix(storage, {4, 6});
    const Matrix column_slice = matrix.slice(1, 2, 3);
    check(column_slice.row(3)[0] == 20 && column_slice.stride(0) == 6);
    check(matrix.slice(0, 4, 0).extent(0) == 0);

    constexpr std::size_t huge = std::numeric_limits<std::size_t>::max();
    check_throws<std::out_of_range>([&] { Matrix(storage, {5, 5}); });
    check_throws<std::out_of_range>([&] { Matrix(storage, 1, {4, 6}, {6, 1}); });
    check_throws<std::out_of_range>([&] { Matrix(storage, 25, {0, 1}, {1, 1}); });
    check_throws<std::length_error>([&] { Matrix(storage, {huge, 2}); });
    check_throws<std::length_error>([&] { Matrix(storage, 2, {2, 2}, {huge - 1, 1}); });
    check_throws<std::out_of_range>([&] { matrix.slice(1, 5, 2); });
    check_throws<std::out_of_range>([&] { matrix.slice(1, 1, huge); });
    check_throws<std::out_of_range>([&] { matrix.slice(2, 0, 1); });
    check_throws<std::length_error>([&] { stride::Buffer(huge / 2); });
}

void test_arena_plans(std::mt19937& generator) {
    for (int repeat = 0; repeat < 2000; ++repeat) {
        std::vector<stride::Lifetime> lifetimes(random_extent(generator, 12));
        for (auto& lifetime : lifetimes) {
            const std::size_t first = random_extent(generator, 10);
            lifetime = {random_extent(generator, 200), first,
                        first + random_extent(generator, 5) - 1};
        }
        const stride::ArenaPlan plan = stride::plan_arena(lifetimes);
        check(plan.capacity_elements >= plan.peak_live_elements);
        for (std::size_t a = 0; a < lifetimes.size(); ++a) {
            check(plan.offsets[a] * sizeof(float) % stride::kBufferAlignment == 0);
            check(plan.offsets[a] + lifetimes[a].elements <= plan.capacity_elements);
            for (std::size_t b = 0; b < a; ++b) {
                const bool same_time = lifetimes[a].first_step <= lifetimes[b].last_step &&
                                       lifetimes[b].first_step <= lifetimes[a].last_step;
                const bool same_space =
                    plan.offsets[a] < plan.offsets[b] + lifetimes[b].elements &&
                    plan.offsets[b] < plan.offsets[a] + lifetimes[a].elements;
                check(!(same_time && same_space));
            }
        }
    }
    check_throws<std::invalid_argument>([] {
        const stride::Lifetime backwards{4, 2, 1};
        stride::plan_arena({&backwards, 1});
    });
}

void test_kernels_agree(std::mt19937& generator) {
    if (!stride::cpu::accelerate_available()) {
        return;
    }
    for (int repeat = 0; repeat < 300; ++repeat) {
        const std::size_t rows = random_extent(generator, 9);
        const std::size_t inputs = random_extent(generator, 70);
        const std::size_t outputs = random_extent(generator, 70);
        const std::size_t padding = random_extent(generator, 5) - 1;
        const auto x = random_values(generator, rows * (inputs + padding));
        const auto weight = random_values(generator, outputs * (inputs + padding));
        const auto bias = random_values(generator, outputs);
        const ConstMatrix x_view = ConstMatrix(x, {rows, inputs + padding}).slice(1, 0, inputs);
        const ConstMatrix weight_view =
            ConstMatrix(weight, {outputs, inputs + padding}).slice(1, padding, inputs);
        std::vector<std::vector<float>> results;
        for (const Kernels kernels : {Kernels::scalar, Kernels::accelerate}) {
            std::vector<float> y(rows * (outputs + padding), 7);
            stride::cpu::project(kernels, x_view, weight_view, bias,
                                 Matrix(y, {rows, outputs + padding}).slice(1, 0, outputs));
            for (std::size_t row = 0; row < rows; ++row) {
                for (std::size_t guard = outputs; guard < outputs + padding; ++guard) {
                    check(y[row * (outputs + padding) + guard] == 7);
                }
            }
            results.push_back(std::move(y));
        }
        check_close(results[1], results[0]);

        const auto up = random_values(generator, rows * outputs);
        const auto gate = random_values(generator, rows * outputs, 30);
        auto scalar_gate = gate;
        auto fast_gate = gate;
        stride::cpu::silu_product(Kernels::scalar, Matrix(scalar_gate, {rows, outputs}),
                                  ConstMatrix(up, {rows, outputs}));
        stride::cpu::silu_product(Kernels::accelerate, Matrix(fast_gate, {rows, outputs}),
                                  ConstMatrix(up, {rows, outputs}));
        check_close(fast_gate, scalar_gate);
    }
}

void test_attention_tiles(std::mt19937& generator) {
    constexpr std::size_t width = 6;
    for (const std::size_t rows : {1U, 63U, 64U, 65U, 130U}) {
        for (const std::size_t cached : {0U, 1U, 17U}) {
            const std::size_t keys = cached + rows;
            const auto q = random_values(generator, rows * width, 3);
            const auto k = random_values(generator, keys * width, 3);
            const auto v = random_values(generator, keys * width);
            std::vector<float> expected(rows * width);
            for (std::size_t row = 0; row < rows; ++row) {
                std::vector<double> scores(cached + row + 1);
                double largest = -std::numeric_limits<double>::infinity();
                for (std::size_t key = 0; key < scores.size(); ++key) {
                    for (std::size_t channel = 0; channel < width; ++channel) {
                        scores[key] += static_cast<double>(q[row * width + channel]) *
                                       k[key * width + channel];
                    }
                    scores[key] /= std::sqrt(static_cast<double>(width));
                    largest = std::max(largest, scores[key]);
                }
                double total = 0;
                for (double& score : scores) {
                    score = std::exp(score - largest);
                    total += score;
                }
                for (std::size_t channel = 0; channel < width; ++channel) {
                    double sum = 0;
                    for (std::size_t key = 0; key < scores.size(); ++key) {
                        sum += scores[key] / total * v[key * width + channel];
                    }
                    expected[row * width + channel] = static_cast<float>(sum);
                }
            }
            for (const Kernels kernels : {Kernels::scalar, Kernels::accelerate}) {
                if (kernels == Kernels::accelerate && !stride::cpu::accelerate_available()) {
                    continue;
                }
                std::vector<float> output(rows * width);
                std::vector<float> scores(stride::cpu::kAttentionTileRows * keys);
                stride::cpu::causal_attention(
                    kernels,
                    {ConstMatrix(q, {rows, width}), ConstMatrix(k, {keys, width}),
                     ConstMatrix(v, {keys, width})},
                    stride::cpu::QueryRows::consecutive_tokens, Matrix(output, {rows, width}),
                    scores);
                check_close(output, expected);
            }
        }
    }
}

void test_extreme_scores() {
    const std::vector<float> q{1000, 1000};
    const std::vector<float> k{1.0F, 1.001F};
    const std::vector<float> v{2, 6};
    for (const Kernels kernels : {Kernels::scalar, Kernels::accelerate}) {
        if (kernels == Kernels::accelerate && !stride::cpu::accelerate_available()) {
            continue;
        }
        std::vector<float> output(2);
        std::vector<float> scores(4);
        const stride::cpu::AttentionInputs inputs{ConstMatrix(q, {2, 1}), ConstMatrix(k, {2, 1}),
                                                  ConstMatrix(v, {2, 1})};
        stride::cpu::causal_attention(kernels, inputs,
                                      stride::cpu::QueryRows::heads_of_last_token,
                                      Matrix(output, {2, 1}), scores);
        check(std::fabs(output[0] - 4.9242F) < 1e-2F && output[0] == output[1]);
        stride::cpu::causal_attention(kernels, inputs,
                                      stride::cpu::QueryRows::consecutive_tokens,
                                      Matrix(output, {2, 1}), scores);
        check(output[0] == 2 && std::fabs(output[1] - 4.9242F) < 1e-2F);
    }
}

const stride::ModelShape kToyShape{3, 24, 40, 6, 2, 50, 200, 1e-6, 10000};

stride::ModelWeights random_weights(std::mt19937& generator, const stride::ModelShape& shape) {
    const auto tensor = [&](std::size_t rows, std::size_t columns) {
        auto owner = std::make_shared<std::vector<float>>(
            random_values(generator, rows * columns, 0.3F));
        const std::span<const float> values(*owner);
        return stride::WeightTensor(std::move(owner), values, rows, columns);
    };
    const std::size_t d = shape.channels;
    const std::size_t k = shape.kv_channels();
    const std::size_t f = shape.intermediate_channels;
    stride::ModelWeights weights{tensor(shape.vocabulary_rows, d), {}, tensor(1, d)};
    for (std::size_t layer = 0; layer < shape.layers; ++layer) {
        weights.layers.push_back({tensor(1, d), tensor(d, d), tensor(1, d), tensor(k, d),
                                  tensor(1, k), tensor(k, d), tensor(1, k), tensor(d, d),
                                  tensor(1, d), tensor(f, d), tensor(f, d), tensor(d, f)});
    }
    return weights;
}

std::vector<std::int64_t> random_ids(std::mt19937& generator, std::size_t count) {
    std::uniform_int_distribution<std::int64_t> token(0, 49);
    std::vector<std::int64_t> ids(count);
    for (auto& id : ids) {
        id = token(generator);
    }
    return ids;
}

void test_model(std::mt19937& generator) {
    const stride::ModelWeights weights = random_weights(generator, kToyShape);
    stride::Model scalar(kToyShape, weights, Kernels::scalar);
    const Kernels fastest =
        stride::cpu::accelerate_available() ? Kernels::accelerate : Kernels::scalar;
    stride::Model fast(kToyShape, weights, fastest);
    for (int repeat = 0; repeat < 10; ++repeat) {
        const auto ids = random_ids(generator, random_extent(generator, 150));
        stride::KeyValueCache full(kToyShape, ids.size());
        const auto expected = scalar.forward(ids, full, {});
        stride::KeyValueCache chunked(kToyShape, 200);
        std::vector<float> logits;
        for (std::size_t start = 0; start < ids.size();) {
            const std::size_t rows =
                std::min(random_extent(generator, 70), ids.size() - start);
            logits = fast.forward(std::span(ids).subspan(start, rows), chunked, {});
            start += rows;
        }
        check(chunked.committed_tokens() == ids.size());
        check_close(logits, expected);
    }

    stride::KeyValueCache cache(kToyShape, 100);
    fast.forward(random_ids(generator, 70), cache, {});
    const std::size_t allocations = fast.arena_usage().allocations;
    while (cache.committed_tokens() < 100) {
        fast.forward(random_ids(generator, 1), cache, {});
    }
    check(fast.arena_usage().allocations == allocations);
    check_throws<std::invalid_argument>([&] { fast.forward(random_ids(generator, 1), cache, {}); });
    check(cache.committed_tokens() == 100);
}

void test_failed_step_is_not_committed(std::mt19937& generator) {
    stride::Model model(kToyShape, random_weights(generator, kToyShape), Kernels::scalar);
    stride::KeyValueCache cache(kToyShape, 20);
    const auto ids = random_ids(generator, 8);
    model.forward(std::span(ids).first(5), cache, {});
    int layers_seen = 0;
    check_throws<std::runtime_error>([&] {
        model.forward(random_ids(generator, 3), cache, [&](std::string_view name, ConstMatrix) {
            if (name == "layer_output" && ++layers_seen == 2) {
                throw std::runtime_error("injected");
            }
        });
    });
    check(cache.committed_tokens() == 5);
    const auto recovered = model.forward(std::span(ids).last(3), cache, {});
    stride::KeyValueCache fresh(kToyShape, 20);
    check_close(recovered, model.forward(ids, fresh, {}));
}

void test_concurrent_callers(std::mt19937& generator) {
    stride::Model model(kToyShape, random_weights(generator, kToyShape), Kernels::scalar);
    const auto ids = random_ids(generator, 12);
    stride::KeyValueCache reference(kToyShape, 12);
    const auto expected = model.forward(ids, reference, {});
    std::vector<std::vector<float>> results(4);
    {
        std::vector<std::jthread> threads;
        for (auto& result : results) {
            threads.emplace_back([&] {
                stride::KeyValueCache cache(kToyShape, 12);
                for (const auto& id : ids) {
                    result = model.forward({&id, 1}, cache, {});
                }
            });
        }
    }
    for (const auto& result : results) {
        check_close(result, expected);
    }
}

}

void test_bf16_weights() {
    const auto owner = std::make_shared<std::vector<std::uint16_t>>(
        std::vector<std::uint16_t>{0x3F80, 0xC000, 0x0001, 0x8000, 0x7F80, 0x4049});
    const std::span<const std::uint16_t> words(*owner);
    const stride::WeightTensor weight(owner, words, 2, 3);
    std::vector<float> row(3);
    weight.copy_row(0, row);
    check(row[0] == 1 && row[1] == -2 && row[2] > 0 && row[2] < 1e-38F);
    weight.copy_row(1, row);
    check(std::signbit(row[0]) && std::isinf(row[1]) && row[2] == 3.140625F);
    check_throws<std::logic_error>([&] { weight.matrix(); });
    check_throws<std::out_of_range>([&] { weight.copy_row(2, row); });
    check_throws<std::out_of_range>([&] { weight.copy_row(0, std::span(row).first(2)); });
    check_throws<std::invalid_argument>([&] { stride::WeightTensor(owner, words, 2, 2); });
}

int main() {
    std::mt19937 generator(20261213);
    test_views();
    test_arena_plans(generator);
    test_kernels_agree(generator);
    test_attention_tiles(generator);
    test_extreme_scores();
    test_bf16_weights();
    test_model(generator);
    test_failed_step_is_not_committed(generator);
    test_concurrent_callers(generator);
    std::puts("native tests passed");
}

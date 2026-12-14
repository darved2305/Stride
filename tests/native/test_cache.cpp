#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <random>
#include <source_location>
#include <thread>
#include <vector>

#include "stride/model.hpp"

namespace {

using stride::cpu::Kernels;

const stride::ModelShape kShape{3, 24, 40, 6, 2, 50, 200, 1e-6, 10000};

void check(bool condition, std::source_location where = std::source_location::current()) {
    if (!condition) {
        std::fprintf(stderr, "check failed at %s:%u\n", where.file_name(), where.line());
        std::exit(1);
    }
}

std::size_t pick(std::mt19937& generator, std::size_t first, std::size_t last) {
    return std::uniform_int_distribution<std::size_t>(first, last)(generator);
}

stride::ModelWeights random_weights(std::mt19937& generator) {
    const auto tensor = [&](std::size_t rows, std::size_t columns) {
        std::normal_distribution<float> normal(0, 0.3F);
        auto owner = std::make_shared<std::vector<float>>(rows * columns);
        for (float& value : *owner) {
            value = normal(generator);
        }
        const std::span<const float> values(*owner);
        return stride::WeightTensor(std::move(owner), values, rows, columns);
    };
    const std::size_t d = kShape.channels;
    const std::size_t k = kShape.kv_channels();
    const std::size_t f = kShape.intermediate_channels;
    stride::ModelWeights weights{tensor(kShape.vocabulary_rows, d), {}, tensor(1, d)};
    for (std::size_t layer = 0; layer < kShape.layers; ++layer) {
        weights.layers.push_back({tensor(1, d), tensor(d, d), tensor(1, d), tensor(k, d),
                                  tensor(1, k), tensor(k, d), tensor(1, k), tensor(d, d),
                                  tensor(1, d), tensor(f, d), tensor(f, d), tensor(d, f)});
    }
    return weights;
}

std::vector<std::int64_t> random_ids(std::mt19937& generator, std::size_t count) {
    std::vector<std::int64_t> ids(count);
    for (auto& id : ids) {
        id = static_cast<std::int64_t>(pick(generator, 0, kShape.vocabulary_rows - 1));
    }
    return ids;
}

struct Pair {
    std::unique_ptr<stride::PagedCache> paged;
    std::unique_ptr<stride::KeyValueCache> contiguous;
};

void test_paged_steps_match_contiguous_steps(std::mt19937& generator) {
    stride::Model model(kShape, random_weights(generator), Kernels::scalar);
    for (const std::size_t tokens_per_page : {1U, 4U, 8U, 16U, 32U}) {
        const std::size_t capacity = 160 / tokens_per_page;
        const auto storage = stride::PagedStorage::create(kShape, capacity, tokens_per_page);
        std::vector<Pair> open;
        std::size_t steps = 0;
        std::size_t shuffled = 0;
        while (steps < 120) {
            const std::size_t choice = pick(generator, 0, 9);
            if (choice < 3 || open.empty()) {
                const std::size_t most = pick(generator, 1, 90);
                if (auto paged = storage->open(most)) {
                    open.push_back({std::move(paged),
                                    std::make_unique<stride::KeyValueCache>(kShape, most)});
                }
                continue;
            }
            const std::size_t index = pick(generator, 0, open.size() - 1);
            Pair& pair = open[index];
            const std::size_t committed = pair.contiguous->committed_tokens();
            const std::size_t room = pair.contiguous->capacity_tokens() - committed;
            check(pair.paged->committed_tokens() == committed);
            if (choice == 9 || room == 0) {
                open.erase(open.begin() + static_cast<std::ptrdiff_t>(index));
                ++shuffled;
            } else if (choice == 8) {
                const std::size_t kept = pick(generator, 0, committed);
                pair.paged->truncate(kept);
                pair.contiguous->truncate(kept);
            } else {
                const std::size_t rows = pick(generator, 1, std::min<std::size_t>(room, 40));
                const auto ids = random_ids(generator, rows);
                check(model.forward(ids, *pair.paged, {}, rows) ==
                      model.forward(ids, *pair.contiguous, {}, rows));
                ++steps;
            }
        }
        check(shuffled > 5);
        open.clear();
        check(storage->usage().free_pages == capacity);
        check(storage->usage().promised_pages == 0);
    }
}

void test_failed_step_leaves_the_sequence_usable(std::mt19937& generator) {
    stride::Model model(kShape, random_weights(generator), Kernels::scalar);
    const auto storage = stride::PagedStorage::create(kShape, 8, 4);
    const auto paged = storage->open(32);
    stride::KeyValueCache contiguous(kShape, 32);
    const auto first = random_ids(generator, 6);
    const auto second = random_ids(generator, 9);
    model.forward(first, *paged, {});
    model.forward(first, contiguous, {});
    bool failed = false;
    try {
        model.forward(random_ids(generator, 9), *paged,
                      [&](std::string_view name, stride::ConstMatrix) {
                          check(paged->committed_tokens() == 6);
                          check(storage->usage().held_pages == 4);
                          if (name == "layer_output") {
                              throw std::runtime_error("injected");
                          }
                      });
    } catch (const std::runtime_error&) {
        failed = true;
    }
    check(failed);
    check(paged->committed_tokens() == 6);
    check(model.forward(second, *paged, {}, 9) == model.forward(second, contiguous, {}, 9));
    const auto rest = random_ids(generator, 17);
    check(model.forward(rest, *paged, {}, 17) == model.forward(rest, contiguous, {}, 17));
    check(storage->usage().held_pages == 8);
}

void test_full_storage_refuses_new_sequences() {
    const auto storage = stride::PagedStorage::create(kShape, 4, 8);
    auto first = storage->open(24);
    const auto second = storage->open(8);
    check(first != nullptr && second != nullptr);
    check(storage->open(1) == nullptr);
    first.reset();
    check(storage->open(24) != nullptr);
}

void test_concurrent_sequences(std::mt19937& generator) {
    const auto weights = random_weights(generator);
    const auto storage = stride::PagedStorage::create(kShape, 16, 8);
    std::vector<std::vector<std::int64_t>> prompts;
    for (int worker = 0; worker < 4; ++worker) {
        prompts.push_back(random_ids(generator, 20));
    }
    std::atomic<bool> running = true;
    std::thread observer([&] {
        while (running) {
            const stride::PoolUsage usage = storage->usage();
            check(usage.promised_pages <= usage.free_pages);
        }
    });
    std::vector<std::thread> workers;
    for (const auto& prompt : prompts) {
        workers.emplace_back([&storage, &weights, &prompt] {
            stride::Model model(kShape, weights, Kernels::scalar);
            for (int repeat = 0; repeat < 10; ++repeat) {
                const auto paged = storage->open(24);
                check(paged != nullptr);
                stride::KeyValueCache contiguous(kShape, 24);
                check(model.forward(prompt, *paged, {}) == model.forward(prompt, contiguous, {}));
                const auto last = std::span(prompt).last(1);
                check(model.forward(last, *paged, {}) == model.forward(last, contiguous, {}));
            }
        });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    running = false;
    observer.join();
    check(storage->usage().free_pages == 16);
}

}

int main() {
    std::mt19937 generator(20261214);
    test_paged_steps_match_contiguous_steps(generator);
    test_failed_step_leaves_the_sequence_usable(generator);
    test_full_storage_refuses_new_sequences();
    test_concurrent_sequences(generator);
    std::puts("all cache checks passed");
}

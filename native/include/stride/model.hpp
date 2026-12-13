#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "stride/arena.hpp"
#include "stride/cpu.hpp"
#include "stride/tensor.hpp"
#include "stride/weights.hpp"

namespace stride {

class NonfiniteActivation : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class KeyValueCache {
public:
    KeyValueCache(const ModelShape& shape, std::size_t capacity_tokens);

    std::size_t committed_tokens() const { return committed_tokens_; }
    std::size_t capacity_tokens() const { return capacity_tokens_; }
    void truncate(std::size_t tokens);
    std::size_t storage_bytes() const { return storage_.bytes(); }

private:
    friend class Model;

    Matrix keys(std::size_t layer, std::size_t head, std::size_t tokens);
    Matrix values(std::size_t layer, std::size_t head, std::size_t tokens);
    Matrix head_storage(std::size_t layer, std::size_t kind, std::size_t head,
                        std::size_t tokens);

    ModelShape shape_;
    std::size_t capacity_tokens_;
    std::size_t committed_tokens_ = 0;
    Buffer storage_;
    std::mutex in_use_;
};

struct ArenaUsage {
    std::size_t capacity_bytes;
    std::size_t planned_bytes;
    std::size_t peak_live_bytes;
    std::size_t allocations;
};

using Recorder = std::function<void(std::string_view name, ConstMatrix activation)>;

class Model {
public:
    Model(const ModelShape& shape, ModelWeights weights, cpu::Kernels kernels);

    std::vector<float> forward(std::span<const std::int64_t> ids, KeyValueCache& cache,
                               const Recorder& record, std::size_t logit_rows = 1);
    const ModelShape& shape() const { return shape_; }
    ArenaUsage arena_usage();

private:
    void run_layer(std::size_t layer, std::size_t rows, KeyValueCache& cache,
                   const Recorder& record);
    void attend(std::size_t layer, Matrix q, KeyValueCache& cache, Matrix attended);
    Matrix slot(std::size_t index, std::size_t rows, std::size_t columns);

    ModelShape shape_;
    ModelWeights weights_;
    cpu::Kernels kernels_;
    Arena arena_;
    std::mutex arena_in_use_;
};

}

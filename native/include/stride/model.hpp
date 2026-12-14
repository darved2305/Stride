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
#include "stride/cache.hpp"
#include "stride/cpu.hpp"
#include "stride/tensor.hpp"
#include "stride/weights.hpp"

namespace stride {

class NonfiniteActivation : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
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

    std::vector<float> forward(std::span<const std::int64_t> ids, SequenceCache& cache,
                               const Recorder& record, std::size_t logit_rows = 1);
    const ModelShape& shape() const { return shape_; }
    ArenaUsage arena_usage();

private:
    std::vector<float> run(std::span<const std::int64_t> ids, SequenceCache& cache,
                           const Recorder& record, std::size_t logit_rows);
    void run_layer(std::size_t layer, std::size_t rows, SequenceCache& cache,
                   const Recorder& record);
    void attend(std::size_t layer, Matrix q, SequenceCache& cache, Matrix attended);
    Matrix slot(std::size_t index, std::size_t rows, std::size_t columns);

    ModelShape shape_;
    ModelWeights weights_;
    cpu::Kernels kernels_;
    Arena arena_;
    std::mutex arena_in_use_;
};

}

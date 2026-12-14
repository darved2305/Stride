#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "stride/model.hpp"
#include "stride/weights.hpp"

namespace stride::metal {

enum class Precision { float16, float32, int8 };

struct Tuning {
    std::size_t prompt_rows_per_submission;
    std::size_t attention_score_bytes;
    std::size_t decode_threads_per_head;
    std::size_t quantized_group;
    std::size_t direct_rows;
    std::size_t prompt_attention_rows;
    std::size_t prompt_attention_keys;
    double working_set_fraction;
    bool matrix_accelerators;
};

struct DeviceInfo {
    std::string name;
    std::size_t recommended_working_set_bytes;
    std::size_t allocated_bytes;
    std::size_t execution_width;
    std::size_t max_threads_per_threadgroup;
    bool matrix_accelerators;
};

struct StepTiming {
    double encode_seconds = 0;
    double gpu_seconds = 0;
    double gpu_span_seconds = 0;
    double wall_seconds = 0;
    std::size_t submissions = 0;
    std::vector<std::pair<std::string, double>> stage_gpu_seconds;
};

class Model;

class KeyValueCache {
public:
    ~KeyValueCache();

    std::size_t committed_tokens() const { return committed_tokens_; }
    std::size_t capacity_tokens() const { return capacity_tokens_; }
    void truncate(std::size_t tokens);
    std::size_t storage_bytes() const;

private:
    friend class Model;
    struct Storage;

    KeyValueCache(const Model* owner, std::size_t capacity_tokens,
                  std::unique_ptr<Storage> storage);

    const Model* owner_;
    std::size_t capacity_tokens_;
    std::size_t committed_tokens_ = 0;
    std::unique_ptr<Storage> storage_;
    std::mutex in_use_;
};

class Model {
public:
    Model(const ModelShape& shape, const ModelWeights& weights, Precision precision,
          const Tuning& tuning);
    ~Model();

    std::unique_ptr<KeyValueCache> create_cache(std::size_t capacity_tokens);
    std::vector<float> forward(std::span<const std::int64_t> ids, KeyValueCache& cache,
                               const Recorder& record, std::size_t logit_rows = 1);
    DeviceInfo device_info() const;
    StepTiming last_step() const;
    bool profiling() const;
    bool fused_prompt_attention() const;
    bool accelerated_prompt_attention() const;
    void set_profiling(bool enabled);

private:
    struct State;

    std::unique_ptr<State> state_;
};

}

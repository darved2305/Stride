#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "stride/model.hpp"
#include "stride/pages.hpp"
#include "stride/weights.hpp"

namespace stride::metal {

enum class Precision { float16, float32, int8 };

struct Tuning {
    std::size_t prompt_rows_per_submission;
    std::size_t attention_score_bytes;
    std::size_t decode_threads_per_head;
    std::size_t decode_split_keys;
    std::size_t decode_splits;
    std::size_t quantized_group;
    std::size_t direct_rows;
    std::size_t direct_projection_rows;
    std::size_t direct_projection_rows_int8;
    std::size_t direct_attention_rows;
    std::size_t direct_gate_rows;
    std::size_t prompt_attention_rows;
    std::size_t prompt_attention_keys;
    double working_set_fraction;
    bool matrix_accelerators;
    bool rotary_prompt;
    bool rotary_decode;
    std::size_t rotary_pairs;
    std::size_t rotary_groups;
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
class PagedStorage;

class KeyValueCache {
public:
    struct Storage;

    ~KeyValueCache();

    std::size_t committed_tokens() const { return committed_tokens_; }
    std::size_t capacity_tokens() const { return capacity_tokens_; }
    void truncate(std::size_t tokens);
    void publish();
    std::size_t storage_bytes() const;

private:
    friend class Model;
    friend class PagedStorage;

    KeyValueCache(const Model* owner, std::size_t capacity_tokens,
                  std::shared_ptr<Storage> storage,
                  std::unique_ptr<PagedSequence> sequence = nullptr);

    const Model* owner_;
    std::size_t capacity_tokens_;
    std::size_t committed_tokens_ = 0;
    std::shared_ptr<Storage> storage_;
    std::unique_ptr<PagedSequence> sequence_;
    std::mutex in_use_;
};

class PagedStorage {
public:
    std::unique_ptr<KeyValueCache> open(std::size_t most_tokens);
    std::unique_ptr<KeyValueCache> open_shared(std::size_t most_tokens,
                                               std::span<const std::int64_t> prompt,
                                               std::string_view scope);
    std::size_t drop_idle(double idle_seconds) { return pages_->drop_idle(idle_seconds); }
    std::map<std::string, std::size_t, std::less<>> idle_pages_by_scope() const {
        return pages_->idle_pages_by_scope();
    }
    std::size_t trim_scope(std::string_view scope, std::size_t most_idle_pages) {
        return pages_->trim_scope(scope, most_idle_pages);
    }
    PoolUsage usage() const { return pages_->usage(); }
    std::span<const std::byte> contents() const;

private:
    friend class Model;

    PagedStorage(const Model* owner, std::size_t most_positions,
                 std::shared_ptr<KeyValueCache::Storage> storage,
                 std::shared_ptr<SharedPages> pages);

    void check_length(std::size_t most_tokens) const;
    std::unique_ptr<KeyValueCache> hold(std::size_t most_tokens,
                                        std::unique_ptr<PagedSequence> sequence);

    const Model* owner_;
    std::size_t most_positions_;
    std::shared_ptr<KeyValueCache::Storage> storage_;
    std::shared_ptr<SharedPages> pages_;
};

struct BatchEntry {
    std::span<const std::int64_t> ids;
    KeyValueCache* cache;
    std::size_t logit_rows;
};

class Model {
public:
    Model(const ModelShape& shape, const ModelWeights& weights, Precision precision,
          const Tuning& tuning);
    ~Model();

    std::unique_ptr<KeyValueCache> create_cache(std::size_t capacity_tokens);
    std::unique_ptr<PagedStorage> create_paged_storage(std::size_t capacity_pages,
                                                       std::size_t tokens_per_page);
    std::vector<float> forward(std::span<const std::int64_t> ids, KeyValueCache& cache,
                               const Recorder& record, std::size_t logit_rows = 1);
    std::vector<std::vector<float>> forward_batch(std::span<const BatchEntry> batch,
                                                  const Recorder& record);
    DeviceInfo device_info() const;
    StepTiming last_step() const;
    bool profiling() const;
    bool fused_prompt_attention() const;
    bool accelerated_prompt_attention() const;
    bool rotary_prompt() const;
    bool rotary_decode() const;
    bool fused_gate() const;
    void set_profiling(bool enabled);

private:
    struct State;

    std::shared_ptr<KeyValueCache::Storage> allocate_storage(std::size_t rows) const;
    static std::vector<std::unique_lock<std::mutex>> lock_caches(
        std::span<const BatchEntry> batch);

    std::unique_ptr<State> state_;
};

}

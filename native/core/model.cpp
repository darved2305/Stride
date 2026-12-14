#include "stride/model.hpp"

#include <algorithm>
#include <string>
#include <utility>

namespace stride {

namespace {

enum Slot : std::size_t {
    kHidden,
    kCosines,
    kSines,
    kNormalized,
    kQ,
    kK,
    kV,
    kScores,
    kAttended,
    kAttentionOutput,
    kMlpInput,
    kGate,
    kUp,
    kMlpOutput,
    kSlotCount,
};

enum Step : std::size_t {
    kInputNorm,
    kProjectQkv,
    kRotateAndAppend,
    kAttend,
    kProjectAttention,
    kAddAttention,
    kPostAttentionNorm,
    kProjectGateUp,
    kActivate,
    kProjectDown,
    kAddMlp,
    kFinalNorm,
};

ArenaPlan plan_layer(const ModelShape& shape, std::size_t rows, std::size_t capacity_tokens) {
    const std::size_t channels = checked_product(rows, shape.channels);
    const std::size_t kv_channels = checked_product(rows, shape.kv_channels());
    const std::size_t intermediate = checked_product(rows, shape.intermediate_channels);
    const std::size_t phases = checked_product(rows, shape.head_width() / 2);
    const std::size_t score_rows =
        rows == 1 ? shape.query_heads / shape.kv_heads : std::min(rows, cpu::kAttentionTileRows);
    const std::size_t scores = checked_product(score_rows, capacity_tokens);

    std::vector<Lifetime> lifetimes(kSlotCount);
    lifetimes[kHidden] = {channels, kInputNorm, kFinalNorm};
    lifetimes[kCosines] = {phases, kInputNorm, kFinalNorm};
    lifetimes[kSines] = {phases, kInputNorm, kFinalNorm};
    lifetimes[kNormalized] = {channels, kInputNorm, kProjectQkv};
    lifetimes[kQ] = {channels, kProjectQkv, kAttend};
    lifetimes[kK] = {kv_channels, kProjectQkv, kRotateAndAppend};
    lifetimes[kV] = {kv_channels, kProjectQkv, kRotateAndAppend};
    lifetimes[kScores] = {scores, kAttend, kAttend};
    lifetimes[kAttended] = {channels, kAttend, kProjectAttention};
    lifetimes[kAttentionOutput] = {channels, kProjectAttention, kAddAttention};
    lifetimes[kMlpInput] = {channels, kPostAttentionNorm, kProjectGateUp};
    lifetimes[kGate] = {intermediate, kProjectGateUp, kProjectDown};
    lifetimes[kUp] = {intermediate, kProjectGateUp, kActivate};
    lifetimes[kMlpOutput] = {channels, kProjectDown, kAddMlp};
    return plan_arena(lifetimes);
}

void copy_rows(ConstMatrix source, Matrix destination) {
    for (std::size_t row = 0; row < source.extent(0); ++row) {
        std::copy_n(source.row(row), source.extent(1), destination.row(row));
    }
}

}

KeyValueCache::KeyValueCache(const ModelShape& shape, std::size_t capacity_tokens)
    : shape_(shape), capacity_tokens_(capacity_tokens) {
    shape.validate();
    if (capacity_tokens == 0 || capacity_tokens > shape.max_positions) {
        throw std::invalid_argument("cache capacity must be between 1 and " +
                                    std::to_string(shape.max_positions) + " tokens");
    }
    storage_ = Buffer(checked_product(checked_product(2 * shape.layers, shape.kv_channels()),
                                      capacity_tokens));
}

void KeyValueCache::truncate(std::size_t tokens) {
    const std::scoped_lock lock(in_use_);
    if (tokens > committed_tokens_) {
        throw std::invalid_argument("cannot keep more tokens than the cache holds");
    }
    committed_tokens_ = tokens;
}

Matrix KeyValueCache::head_storage(std::size_t layer, std::size_t kind, std::size_t head,
                                   std::size_t tokens) {
    const std::size_t head_elements = capacity_tokens_ * shape_.head_width();
    const std::size_t index = (2 * layer + kind) * shape_.kv_heads + head;
    return {storage_.span().subspan(index * head_elements, head_elements),
            {tokens, shape_.head_width()}};
}

Matrix KeyValueCache::keys(std::size_t layer, std::size_t head, std::size_t tokens) {
    return head_storage(layer, 0, head, tokens);
}

Matrix KeyValueCache::values(std::size_t layer, std::size_t head, std::size_t tokens) {
    return head_storage(layer, 1, head, tokens);
}

Model::Model(const ModelShape& shape, ModelWeights weights, cpu::Kernels kernels)
    : shape_(shape), weights_(std::move(weights)), kernels_(kernels) {
    shape_.validate();
    weights_.validate(shape_);
    if (!weights_.is_float32()) {
        throw std::invalid_argument("the CPU model needs float32 weights");
    }
    if (kernels == cpu::Kernels::accelerate && !cpu::accelerate_available()) {
        throw std::invalid_argument("this build does not include Accelerate");
    }
}

Matrix Model::slot(std::size_t index, std::size_t rows, std::size_t columns) {
    return {arena_.slot(index), {rows, columns}};
}

void Model::attend(std::size_t layer, Matrix q, KeyValueCache& cache, Matrix attended) {
    const std::size_t rows = q.extent(0);
    const std::size_t width = shape_.head_width();
    const std::size_t visible_tokens = cache.committed_tokens_ + rows;
    const std::size_t queries_per_kv_head = shape_.query_heads / shape_.kv_heads;
    const std::span<float> scores = arena_.slot(kScores);
    for (std::size_t kv_head = 0; kv_head < shape_.kv_heads; ++kv_head) {
        const Matrix k = cache.keys(layer, kv_head, visible_tokens);
        const Matrix v = cache.values(layer, kv_head, visible_tokens);
        const std::size_t first_head = kv_head * queries_per_kv_head;
        if (rows == 1) {
            const std::size_t group_channels = queries_per_kv_head * width;
            const auto group = [&](Matrix heads) {
                return Matrix({heads.row(0) + first_head * width, group_channels},
                              {queries_per_kv_head, width});
            };
            cpu::causal_attention(kernels_, {group(q), k, v}, cpu::QueryRows::heads_of_last_token,
                                  group(attended), scores);
            continue;
        }
        for (std::size_t head = first_head; head < first_head + queries_per_kv_head; ++head) {
            cpu::causal_attention(kernels_, {q.slice(1, head * width, width), k, v},
                                  cpu::QueryRows::consecutive_tokens,
                                  attended.slice(1, head * width, width), scores);
        }
    }
}

void Model::run_layer(std::size_t layer, std::size_t rows, KeyValueCache& cache,
                      const Recorder& record) {
    const LayerWeights& weights = weights_.layers[layer];
    const std::size_t channels = shape_.channels;
    const std::size_t width = shape_.head_width();
    const std::size_t cached_tokens = cache.committed_tokens_;
    const std::size_t visible_tokens = cached_tokens + rows;
    const Matrix hidden = slot(kHidden, rows, channels);
    const Matrix cosines = slot(kCosines, rows, width / 2);
    const Matrix sines = slot(kSines, rows, width / 2);
    const auto observe = [&](std::string_view name, ConstMatrix activation) {
        if (record) {
            record(name, activation);
        }
    };

    const Matrix normalized = slot(kNormalized, rows, channels);
    cpu::rms_norm(hidden, weights.input_norm.vector(), shape_.norm_epsilon, normalized);
    arena_.finish_step(kInputNorm);

    const Matrix q = slot(kQ, rows, channels);
    const Matrix k = slot(kK, rows, shape_.kv_channels());
    const Matrix v = slot(kV, rows, shape_.kv_channels());
    cpu::project(kernels_, normalized, weights.q_weight.matrix(), weights.q_bias.vector(), q);
    cpu::project(kernels_, normalized, weights.k_weight.matrix(), weights.k_bias.vector(), k);
    cpu::project(kernels_, normalized, weights.v_weight.matrix(), weights.v_bias.vector(), v);
    arena_.finish_step(kProjectQkv);

    cpu::rotate(q, width, cosines, sines);
    cpu::rotate(k, width, cosines, sines);
    observe("q_rotated", q);
    observe("k_rotated", k);
    observe("v", v);
    for (std::size_t head = 0; head < shape_.kv_heads; ++head) {
        copy_rows(k.slice(1, head * width, width),
                  cache.keys(layer, head, visible_tokens).slice(0, cached_tokens, rows));
        copy_rows(v.slice(1, head * width, width),
                  cache.values(layer, head, visible_tokens).slice(0, cached_tokens, rows));
    }
    arena_.finish_step(kRotateAndAppend);

    const Matrix attended = slot(kAttended, rows, channels);
    attend(layer, q, cache, attended);
    arena_.finish_step(kAttend);

    const Matrix attention_output = slot(kAttentionOutput, rows, channels);
    cpu::project(kernels_, attended, weights.o_weight.matrix(), {}, attention_output);
    observe("attention_output", attention_output);
    arena_.finish_step(kProjectAttention);
    cpu::add(hidden, attention_output);
    arena_.finish_step(kAddAttention);

    const Matrix mlp_input = slot(kMlpInput, rows, channels);
    cpu::rms_norm(hidden, weights.post_attention_norm.vector(), shape_.norm_epsilon, mlp_input);
    arena_.finish_step(kPostAttentionNorm);

    const Matrix gate = slot(kGate, rows, shape_.intermediate_channels);
    const Matrix up = slot(kUp, rows, shape_.intermediate_channels);
    cpu::project(kernels_, mlp_input, weights.gate_weight.matrix(), {}, gate);
    cpu::project(kernels_, mlp_input, weights.up_weight.matrix(), {}, up);
    arena_.finish_step(kProjectGateUp);
    cpu::silu_product(kernels_, gate, up);
    arena_.finish_step(kActivate);

    const Matrix mlp_output = slot(kMlpOutput, rows, channels);
    cpu::project(kernels_, gate, weights.down_weight.matrix(), {}, mlp_output);
    observe("mlp_output", mlp_output);
    arena_.finish_step(kProjectDown);
    cpu::add(hidden, mlp_output);
    arena_.finish_step(kAddMlp);
    observe("layer_output", hidden);

    if (!cpu::all_finite(hidden)) {
        throw NonfiniteActivation("layer " + std::to_string(layer) +
                                  " produced a nonfinite activation");
    }
}

std::vector<float> Model::forward(std::span<const std::int64_t> ids, KeyValueCache& cache,
                                  const Recorder& record, std::size_t logit_rows) {
    const std::scoped_lock lock(arena_in_use_, cache.in_use_);
    const std::size_t rows = ids.size();
    if (rows == 0) {
        throw std::invalid_argument("token IDs must not be empty");
    }
    if (logit_rows == 0 || logit_rows > rows) {
        throw std::invalid_argument("cannot score more rows than tokens");
    }
    if (cache.shape_ != shape_) {
        throw std::invalid_argument("cache belongs to a different model shape");
    }
    if (rows > cache.capacity_tokens_ - cache.committed_tokens_) {
        throw std::invalid_argument(std::to_string(rows) + " rows do not fit after " +
                                    std::to_string(cache.committed_tokens_) + " of " +
                                    std::to_string(cache.capacity_tokens_) + " cached tokens");
    }
    for (const std::int64_t id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= shape_.vocabulary_rows) {
            throw std::invalid_argument("token ID is outside the vocabulary");
        }
    }

    arena_.prepare(plan_layer(shape_, rows, cache.capacity_tokens_));
    const std::size_t channels = shape_.channels;
    const Matrix hidden = slot(kHidden, rows, channels);
    for (std::size_t row = 0; row < rows; ++row) {
        std::copy_n(weights_.embedding.matrix().row(static_cast<std::size_t>(ids[row])), channels,
                    hidden.row(row));
    }
    cpu::rotary_phases(cache.committed_tokens_, shape_.rope_base,
                       slot(kCosines, rows, shape_.head_width() / 2),
                       slot(kSines, rows, shape_.head_width() / 2));
    if (record) {
        record("embedding", hidden);
    }
    for (std::size_t layer = 0; layer < shape_.layers; ++layer) {
        run_layer(layer, rows, cache, record);
    }

    std::vector<float> last_rows(checked_product(logit_rows, channels));
    const Matrix normalized(last_rows, {logit_rows, channels});
    cpu::rms_norm(hidden.slice(0, rows - logit_rows, logit_rows), weights_.final_norm.vector(), shape_.norm_epsilon,
                  normalized);
    arena_.finish_step(kFinalNorm);
    if (record) {
        record("final_norm", normalized);
    }
    std::vector<float> logits(checked_product(logit_rows, shape_.vocabulary_rows));
    cpu::project(kernels_, normalized, weights_.embedding.matrix(), {},
                 Matrix(logits, {logit_rows, shape_.vocabulary_rows}));
    cache.committed_tokens_ += rows;
    return logits;
}

ArenaUsage Model::arena_usage() {
    const std::scoped_lock lock(arena_in_use_);
    return {arena_.capacity_bytes(), arena_.planned_bytes(), arena_.peak_live_bytes(),
            arena_.allocations()};
}

}

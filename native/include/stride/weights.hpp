#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "stride/tensor.hpp"

namespace stride {

struct ModelShape {
    std::size_t layers;
    std::size_t channels;
    std::size_t intermediate_channels;
    std::size_t query_heads;
    std::size_t kv_heads;
    std::size_t vocabulary_rows;
    std::size_t max_positions;
    double norm_epsilon;
    double rope_base;

    std::size_t head_width() const { return channels / query_heads; }
    std::size_t kv_channels() const { return kv_heads * head_width(); }
    void validate() const;
    bool operator==(const ModelShape&) const = default;
};

class WeightTensor {
public:
    WeightTensor(std::shared_ptr<const void> owner, std::span<const float> values,
                 std::size_t rows, std::size_t columns);
    WeightTensor(std::shared_ptr<const void> owner, std::span<const std::uint16_t> bf16_words,
                 std::size_t rows, std::size_t columns);

    std::size_t rows() const { return rows_; }
    std::size_t columns() const { return columns_; }
    bool is_float32() const { return bf16_words_.data() == nullptr; }
    ConstMatrix matrix() const;
    std::span<const float> vector() const { return {matrix().data(), columns_}; }
    void copy_row(std::size_t row, std::span<float> destination) const;

private:
    void check_element_count(std::size_t elements) const;

    std::shared_ptr<const void> owner_;
    std::span<const float> values_;
    std::span<const std::uint16_t> bf16_words_;
    std::size_t rows_;
    std::size_t columns_;
};

struct LayerWeights {
    WeightTensor input_norm;
    WeightTensor q_weight;
    WeightTensor q_bias;
    WeightTensor k_weight;
    WeightTensor k_bias;
    WeightTensor v_weight;
    WeightTensor v_bias;
    WeightTensor o_weight;
    WeightTensor post_attention_norm;
    WeightTensor gate_weight;
    WeightTensor up_weight;
    WeightTensor down_weight;
};

struct ModelWeights {
    WeightTensor embedding;
    std::vector<LayerWeights> layers;
    WeightTensor final_norm;

    void validate(const ModelShape& shape) const;
    bool is_float32() const;
};

}

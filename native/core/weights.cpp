#include "stride/weights.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>

namespace stride {

namespace {

void require_shape(const WeightTensor& tensor, std::size_t rows, std::size_t columns,
                   const std::string& name) {
    if (tensor.rows() != rows || tensor.columns() != columns) {
        throw std::invalid_argument(name + " has the wrong shape");
    }
}

}

void ModelShape::validate() const {
    for (const std::size_t extent : {layers, channels, intermediate_channels, query_heads,
                                     kv_heads, vocabulary_rows, max_positions}) {
        if (extent == 0) {
            throw std::invalid_argument("model dimensions must be positive");
        }
    }
    if (channels % query_heads != 0 || query_heads % kv_heads != 0 || head_width() % 2 != 0) {
        throw std::invalid_argument("attention heads do not divide the channels evenly");
    }
    if (!(norm_epsilon > 0) || !std::isfinite(norm_epsilon) || !(rope_base > 0) ||
        !std::isfinite(rope_base)) {
        throw std::invalid_argument("norm epsilon and rotary base must be positive and finite");
    }
}

WeightTensor::WeightTensor(std::shared_ptr<const void> owner, std::span<const float> values,
                           std::size_t rows, std::size_t columns)
    : owner_(std::move(owner)), values_(values), rows_(rows), columns_(columns) {
    check_element_count(values.size());
}

WeightTensor::WeightTensor(std::shared_ptr<const void> owner,
                           std::span<const std::uint16_t> bf16_words, std::size_t rows,
                           std::size_t columns)
    : owner_(std::move(owner)), bf16_words_(bf16_words), rows_(rows), columns_(columns) {
    check_element_count(bf16_words.size());
}

void WeightTensor::check_element_count(std::size_t elements) const {
    if (elements != checked_product(rows_, columns_)) {
        throw std::invalid_argument("weight element count does not match its shape");
    }
}

ConstMatrix WeightTensor::matrix() const {
    if (!is_float32()) {
        throw std::logic_error("BF16 weights have no float32 view");
    }
    return {values_, {rows_, columns_}};
}

void WeightTensor::copy_row(std::size_t row, std::span<float> destination) const {
    if (row >= rows_ || destination.size() != columns_) {
        throw std::out_of_range("weight row does not match its destination");
    }
    if (is_float32()) {
        std::ranges::copy(values_.subspan(row * columns_, columns_), destination.begin());
        return;
    }
    std::ranges::transform(bf16_words_.subspan(row * columns_, columns_), destination.begin(),
                           [](std::uint16_t word) {
                               return std::bit_cast<float>(static_cast<std::uint32_t>(word) << 16);
                           });
}

bool ModelWeights::is_float32() const {
    return embedding.is_float32() && final_norm.is_float32() &&
           std::ranges::all_of(layers, [](const LayerWeights& layer) {
               return std::ranges::all_of(
                   std::initializer_list<const WeightTensor*>{
                       &layer.input_norm, &layer.q_weight, &layer.q_bias, &layer.k_weight,
                       &layer.k_bias, &layer.v_weight, &layer.v_bias, &layer.o_weight,
                       &layer.post_attention_norm, &layer.gate_weight, &layer.up_weight,
                       &layer.down_weight},
                   [](const WeightTensor* weight) { return weight->is_float32(); });
           });
}

void ModelWeights::validate(const ModelShape& shape) const {
    const std::size_t d = shape.channels;
    const std::size_t k = shape.kv_channels();
    const std::size_t f = shape.intermediate_channels;
    if (layers.size() != shape.layers) {
        throw std::invalid_argument("layer count does not match the model");
    }
    require_shape(embedding, shape.vocabulary_rows, d, "embedding");
    require_shape(final_norm, 1, d, "final_norm");
    for (const LayerWeights& layer : layers) {
        require_shape(layer.input_norm, 1, d, "input_norm");
        require_shape(layer.q_weight, d, d, "q_weight");
        require_shape(layer.q_bias, 1, d, "q_bias");
        require_shape(layer.k_weight, k, d, "k_weight");
        require_shape(layer.k_bias, 1, k, "k_bias");
        require_shape(layer.v_weight, k, d, "v_weight");
        require_shape(layer.v_bias, 1, k, "v_bias");
        require_shape(layer.o_weight, d, d, "o_weight");
        require_shape(layer.post_attention_norm, 1, d, "post_attention_norm");
        require_shape(layer.gate_weight, f, d, "gate_weight");
        require_shape(layer.up_weight, f, d, "up_weight");
        require_shape(layer.down_weight, d, f, "down_weight");
    }
}

}

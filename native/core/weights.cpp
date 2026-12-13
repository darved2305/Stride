#include "stride/weights.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace stride {

namespace {

void require_shape(const WeightTensor& tensor, std::size_t rows, std::size_t columns,
                   const std::string& name) {
    if (tensor.matrix().extent(0) != rows || tensor.matrix().extent(1) != columns) {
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
    : owner_(std::move(owner)), matrix_(values, {rows, columns}) {
    if (values.size() != checked_product(rows, columns)) {
        throw std::invalid_argument("weight element count does not match its shape");
    }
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

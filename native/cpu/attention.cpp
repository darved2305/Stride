#include "stride/cpu.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#ifdef STRIDE_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace stride::cpu {

namespace {

void exponentiate([[maybe_unused]] Kernels kernels, float* values, std::size_t length) {
#ifdef STRIDE_USE_ACCELERATE
    if (kernels == Kernels::accelerate) {
        const int count = static_cast<int>(length);
        vvexpf(values, values, &count);
        return;
    }
#endif
    for (std::size_t i = 0; i < length; ++i) {
        values[i] = std::exp(values[i]);
    }
}

void causal_softmax(Kernels kernels, Matrix scores, std::size_t first_visible_end,
                    std::size_t visible_growth) {
    for (std::size_t row = 0; row < scores.extent(0); ++row) {
        const std::size_t visible_end = first_visible_end + row * visible_growth;
        float* values = scores.row(row);
        const float largest = *std::max_element(values, values + visible_end);
        for (std::size_t key = 0; key < visible_end; ++key) {
            values[key] -= largest;
        }
        exponentiate(kernels, values, visible_end);
        double total = 0;
        for (std::size_t key = 0; key < visible_end; ++key) {
            total += values[key];
        }
        const auto scale = static_cast<float>(1.0 / total);
        for (std::size_t key = 0; key < visible_end; ++key) {
            values[key] *= scale;
        }
        std::fill(values + visible_end, values + scores.extent(1), 0.0F);
    }
}

void weighted_sum_scalar(ConstMatrix probabilities, ConstMatrix v, Matrix output) {
    for (std::size_t row = 0; row < probabilities.extent(0); ++row) {
        for (std::size_t channel = 0; channel < v.extent(1); ++channel) {
            double total = 0;
            for (std::size_t key = 0; key < v.extent(0); ++key) {
                total += static_cast<double>(probabilities.row(row)[key]) * v.row(key)[channel];
            }
            output.row(row)[channel] = static_cast<float>(total);
        }
    }
}

void weighted_sum(Kernels kernels, ConstMatrix probabilities, ConstMatrix v, Matrix output) {
#ifdef STRIDE_USE_ACCELERATE
    if (kernels == Kernels::accelerate) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    static_cast<__LAPACK_int>(probabilities.extent(0)),
                    static_cast<__LAPACK_int>(v.extent(1)),
                    static_cast<__LAPACK_int>(v.extent(0)), 1.0F, probabilities.data(),
                    static_cast<__LAPACK_int>(probabilities.stride(0)), v.data(),
                    static_cast<__LAPACK_int>(v.stride(0)), 0.0F, output.data(),
                    static_cast<__LAPACK_int>(output.stride(0)));
        return;
    }
#endif
    if (kernels != Kernels::scalar) {
        throw std::invalid_argument("this build does not include Accelerate");
    }
    weighted_sum_scalar(probabilities, v, output);
}

}

void causal_attention(Kernels kernels, const AttentionInputs& inputs, QueryRows query_rows,
                      Matrix output, std::span<float> scores) {
    const auto& [q, k, v] = inputs;
    const std::size_t rows = q.extent(0);
    const std::size_t width = q.extent(1);
    const std::size_t keys = k.extent(0);
    const std::size_t visible_growth = query_rows == QueryRows::consecutive_tokens ? 1 : 0;
    if (rows == 0 || keys == 0 || keys < rows * visible_growth || v.extent(0) != keys ||
        k.extent(1) != width || v.extent(1) != width || output.extent(0) != rows ||
        output.extent(1) != width) {
        throw std::invalid_argument("attention shapes do not match");
    }
    const std::size_t first_visible_end = keys - (rows - 1) * visible_growth;
    const auto scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(width)));
    for (std::size_t start = 0; start < rows; start += kAttentionTileRows) {
        const std::size_t tile_rows = std::min(kAttentionTileRows, rows - start);
        const std::size_t tile_visible_end = first_visible_end + start * visible_growth;
        const std::size_t visible_keys = tile_visible_end + (tile_rows - 1) * visible_growth;
        const Matrix tile_scores(scores, {tile_rows, visible_keys});
        project(kernels, q.slice(0, start, tile_rows), k.slice(0, 0, visible_keys), {},
                tile_scores);
        for (std::size_t row = 0; row < tile_rows; ++row) {
            float* values = tile_scores.row(row);
            for (std::size_t key = 0; key < visible_keys; ++key) {
                values[key] *= scale;
            }
        }
        causal_softmax(kernels, tile_scores, tile_visible_end, visible_growth);
        weighted_sum(kernels, tile_scores, v.slice(0, 0, visible_keys),
                     output.slice(0, start, tile_rows));
    }
}

}

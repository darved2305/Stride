#pragma once

#include <cstddef>
#include <span>

#include "stride/tensor.hpp"

namespace stride::cpu {

enum class Kernels { scalar, accelerate };

bool accelerate_available();

void project(Kernels kernels, ConstMatrix x, ConstMatrix weight, std::span<const float> bias,
             Matrix y);
void rms_norm(ConstMatrix x, std::span<const float> gain, double epsilon, Matrix y);
void rotary_phases(std::size_t first_position, double base, Matrix cosines, Matrix sines);
void rotate(Matrix heads, std::size_t head_width, ConstMatrix cosines, ConstMatrix sines);
void silu_product(Kernels kernels, Matrix gate, ConstMatrix up);
void add(Matrix residual, ConstMatrix delta);
bool all_finite(ConstMatrix x);

inline constexpr std::size_t kAttentionTileRows = 64;

struct AttentionInputs {
    ConstMatrix q;
    ConstMatrix k;
    ConstMatrix v;
};

enum class QueryRows { consecutive_tokens, heads_of_last_token };

void causal_attention(Kernels kernels, const AttentionInputs& inputs, QueryRows query_rows,
                      Matrix output, std::span<float> scores);

}

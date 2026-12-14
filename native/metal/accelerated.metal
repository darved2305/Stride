#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#define UNROLL _Pragma("clang loop unroll(full)")

constant uint kTileSide = 16;
constant uint kKeyStep = 2 * kTileSide;
constant uint kRowSlots = 2;
constant uint kNarrowColumns = 4;
constant uint kWideColumns = 8;
constant uint kDepthTiles = HEAD_VECTORS * 4 / kTileSide;
constant uint kValueTiles = HEAD_VECTORS * 4 / kKeyStep;

typedef vec<float, kRowSlots * kNarrowColumns> Narrow;
typedef vec<float, kRowSlots * kWideColumns> Wide;
typedef vec<float, kRowSlots> RowValues;

struct ExactLayout {
    static constexpr bool relaxed() { return false; }
    uint lane;
    uint row;
    uint column;

    ExactLayout(uint index)
        : lane(index),
          row((index / 4 & 4) + index / 2 % 4),
          column((index / 4 & 2) * 2 + index % 2 * 2) {}

    uint row_at(uint slot) const { return row + slot * 8; }
    uint column_at(uint index) const { return column + index % 2 + index / 2 * 8; }
    static constexpr uint element(uint slot, uint index) { return slot * kWideColumns + index; }
};

struct RelaxedLayout {
    static constexpr bool relaxed() { return true; }
    uint lane;
    uint row;
    uint column;

    RelaxedLayout(uint index)
        : lane(index),
          row((index / 4 & 4) + index / 2 % 4),
          column((index / 4 & 2) * 4 + index % 2 * 4) {}

    uint row_at(uint slot) const { return row + slot * 8; }
    uint column_at(uint index) const { return column + index % 4 + index / 4 * 16; }
    static constexpr uint element(uint slot, uint index) {
        return index / 4 * 8 + slot * 4 + index % 4;
    }
};

typedef conditional_t<is_same_v<stored, half>, RelaxedLayout, ExactLayout> ValueLayout;

template <bool kTransposeRight, typename Layout>
inline void multiply_accumulate(thread Wide& total, Narrow left, Wide right) {
    constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(
        kTileSide, kKeyStep, kTileSide, false, kTransposeRight, Layout::relaxed(),
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<descriptor, execution_simdgroup> operation;
    auto left_input = operation.template get_left_input_cooperative_tensor<float, float, float>();
    auto right_input = operation.template get_right_input_cooperative_tensor<float, float, float>();
    auto destination =
        operation.template get_destination_cooperative_tensor<decltype(left_input),
                                                              decltype(right_input), float>();
    UNROLL for (uint index = 0; index < kRowSlots * kNarrowColumns; ++index) {
        left_input[index] = left[index];
    }
    UNROLL for (uint slot = 0; slot < kRowSlots; ++slot) {
        UNROLL for (uint index = 0; index < kWideColumns; ++index) {
            const uint element = Layout::element(slot, index);
            right_input[element] = right[slot * kWideColumns + index];
            destination[element] = total[slot * kWideColumns + index];
        }
    }
    operation.run(left_input, right_input, destination);
    UNROLL for (uint slot = 0; slot < kRowSlots; ++slot) {
        UNROLL for (uint index = 0; index < kWideColumns; ++index) {
            total[slot * kWideColumns + index] = destination[Layout::element(slot, index)];
        }
    }
}

inline Narrow load_queries(device const float* source, uint stride, ExactLayout held, uint rows) {
    Narrow tile;
    UNROLL for (uint slot = 0; slot < kRowSlots; ++slot) {
        const uint row = held.row_at(slot);
        UNROLL for (uint index = 0; index < kNarrowColumns; ++index) {
            tile[slot * kNarrowColumns + index] =
                row < rows ? source[row * stride + held.column_at(index)] : 0;
        }
    }
    return tile;
}

struct CachedRows {
    uint stride;
    uint first_key;
    device const uint* pages;

    uint start(uint key) const thread { return stored_row(pages, first_key + key) * stride; }
    CachedRows skip(uint keys) const thread { return {stride, first_key + keys, pages}; }
};

template <bool kPartial>
inline Wide load_keys(device const float* source, CachedRows rows, ExactLayout held, uint keys) {
    Wide tile;
    UNROLL for (uint slot = 0; slot < kRowSlots; ++slot) {
        UNROLL for (uint index = 0; index < kWideColumns; ++index) {
            const uint key = held.column_at(index);
            tile[slot * kWideColumns + index] =
                !kPartial || key < keys ? source[rows.start(key) + held.row_at(slot)] : 0;
        }
    }
    return tile;
}

template <bool kPartial, typename Element>
inline Wide load_values(device const Element* source, CachedRows rows, ValueLayout held,
                        uint keys) {
    Wide tile;
    UNROLL for (uint slot = 0; slot < kRowSlots; ++slot) {
        const uint key = held.row_at(slot);
        UNROLL for (uint index = 0; index < kWideColumns; ++index) {
            tile[slot * kWideColumns + index] =
                !kPartial || key < keys ? float(source[rows.start(key) + held.column_at(index)])
                                              : 0;
        }
    }
    return tile;
}

inline Narrow weights_for(Wide scores, uint part, ExactLayout) {
    Narrow weights;
    UNROLL for (uint slot = 0; slot < kRowSlots; ++slot) {
        UNROLL for (uint index = 0; index < kNarrowColumns; ++index) {
            weights[slot * kNarrowColumns + index] =
                scores[slot * kWideColumns + part * kNarrowColumns + index];
        }
    }
    return weights;
}

inline Narrow weights_for(Wide scores, uint part, RelaxedLayout held) {
    const Narrow exact = weights_for(scores, part, ExactLayout(held.lane));
    const uint row_lanes = held.lane & ~9u;
    const uint upper_half = held.lane / 8 % 2;
    Narrow weights;
    UNROLL for (uint pair = 0; pair < kNarrowColumns / 2; ++pair) {
        const uint source = row_lanes + held.lane % 2 * 8 + pair;
        const float4 low = simd_shuffle(float4(exact[0], exact[1], exact[4], exact[5]), source);
        const float4 high = simd_shuffle(float4(exact[2], exact[3], exact[6], exact[7]), source);
        const float4 chosen = select(low, high, bool4(upper_half));
        weights[pair * 2] = chosen[0];
        weights[pair * 2 + 1] = chosen[1];
        weights[kNarrowColumns + pair * 2] = chosen[2];
        weights[kNarrowColumns + pair * 2 + 1] = chosen[3];
    }
    return weights;
}

inline RowValues row_max(Wide tile, RowValues largest) {
    UNROLL for (uint slot = 0; slot < kRowSlots; ++slot) {
        UNROLL for (uint index = 0; index < kWideColumns; ++index) {
            largest[slot] = max(largest[slot], tile[slot * kWideColumns + index]);
        }
    }
    largest = max(largest, simd_shuffle_xor(largest, 1));
    return max(largest, simd_shuffle_xor(largest, 8));
}

inline RowValues row_sum(Wide tile) {
    RowValues sum = 0;
    UNROLL for (uint slot = 0; slot < kRowSlots; ++slot) {
        UNROLL for (uint index = 0; index < kWideColumns; ++index) {
            sum[slot] += tile[slot * kWideColumns + index];
        }
    }
    sum += simd_shuffle_xor(sum, 1);
    return sum + simd_shuffle_xor(sum, 8);
}

inline void scale_rows(thread Wide& tile, RowValues factor) {
    UNROLL for (uint slot = 0; slot < kRowSlots; ++slot) {
        UNROLL for (uint index = 0; index < kWideColumns; ++index) {
            tile[slot * kWideColumns + index] *= factor[slot];
        }
    }
}

struct Attention {
    Narrow query[kDepthTiles];
    Wide attended[kValueTiles];
    RowValues largest;
    RowValues total;

    template <bool kPartial, typename Element>
    void add_keys(device const float* keys, device const Element* values, CachedRows rows,
                  ExactLayout held, uint present_keys, uint query_position) thread {
        const uint first_key = rows.first_key;
        const ValueLayout held_values(held.lane);
        Wide scores = 0;
        UNROLL for (uint tile = 0; tile < kDepthTiles; ++tile) {
            multiply_accumulate<true, ExactLayout>(
                scores, query[tile],
                load_keys<kPartial>(keys + tile * kTileSide, rows, held, present_keys));
        }
        if (first_key + kKeyStep > query_position) {
            UNROLL for (uint slot = 0; slot < kRowSlots; ++slot) {
                UNROLL for (uint index = 0; index < kWideColumns; ++index) {
                    const bool visible =
                        first_key + held.column_at(index) <= query_position + held.row_at(slot);
                    const uint element = slot * kWideColumns + index;
                    scores[element] = visible ? scores[element] : -INFINITY;
                }
            }
        }
        const RowValues step_largest = row_max(scores, largest);
        UNROLL for (uint slot = 0; slot < kRowSlots; ++slot) {
            UNROLL for (uint index = 0; index < kWideColumns; ++index) {
                const uint element = slot * kWideColumns + index;
                scores[element] = exp(scores[element] - step_largest[slot]);
            }
        }
        const RowValues rescale = exp(largest - step_largest);
        largest = step_largest;
        total = total * rescale + row_sum(scores);
        UNROLL for (uint tile = 0; tile < kValueTiles; ++tile) {
            scale_rows(attended[tile], rescale);
        }
        UNROLL for (uint part = 0; part < kKeyStep / kTileSide; ++part) {
            const Narrow weights = weights_for(scores, part, held_values);
            const uint skipped_keys = part * kTileSide;
            const uint part_keys = present_keys - min(present_keys, skipped_keys);
            UNROLL for (uint tile = 0; tile < kValueTiles; ++tile) {
                multiply_accumulate<false, ValueLayout>(
                    attended[tile], weights,
                    load_values<kPartial>(values + tile * kKeyStep, rows.skip(skipped_keys),
                                          held_values, part_keys));
            }
        }
    }
};

kernel void check_accelerated_multiply(device const float* left [[buffer(0)]],
                                       device const float* right [[buffer(1)]],
                                       device const float* values [[buffer(2)]],
                                       device float* results [[buffer(3)]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const ExactLayout held(lane);
    const ValueLayout held_values(lane);
    Wide scores = 0;
    multiply_accumulate<true, ExactLayout>(scores, load_queries(left, kTileSide, held, kTileSide),
                              load_keys<false>(right, CachedRows{kTileSide, 0, nullptr}, held,
                                               kKeyStep));
    Wide combined = 0;
    UNROLL for (uint part = 0; part < kKeyStep / kTileSide; ++part) {
        multiply_accumulate<false, ValueLayout>(
            combined, weights_for(scores, part, held_values),
            load_values<false>(values, CachedRows{kKeyStep, part * kTileSide, nullptr}, held_values,
                               kTileSide));
    }
    const RowValues largest = row_max(scores, RowValues(-INFINITY));
    const RowValues sum = row_sum(scores);
    UNROLL for (uint slot = 0; slot < kRowSlots; ++slot) {
        const uint row = held.row_at(slot);
        UNROLL for (uint index = 0; index < kWideColumns; ++index) {
            results[row * kKeyStep + held_values.column_at(index)] =
                combined[slot * kWideColumns + index];
        }
        results[kTileSide * kKeyStep + row] = largest[slot];
        results[kTileSide * kKeyStep + kTileSide + row] = sum[slot];
    }
}

kernel void attend_prompt_accelerated(device const float* q [[buffer(0)]],
                                      device const float* k [[buffer(1)]],
                                      device const stored* v [[buffer(2)]],
                                      device stored* output [[buffer(3)]],
                                      constant AttentionShape& shape [[buffer(4)]],
                                      constant uint& rows [[buffer(5)]],
                                      device const uint* pages [[buffer(6), function_constant(kPaged)]],
                                      uint2 block [[threadgroup_position_in_grid]],
                                      uint2 blocks [[threadgroups_per_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const ExactLayout held(lane);
    const ValueLayout held_values(lane);
    const uint width = kDepthTiles * kTileSide;
    const uint first_row = (blocks.x - 1 - block.x) * kTileSide;
    const uint block_rows = min(kTileSide, rows - first_row);
    const uint row_stride = shape.query_heads * width;
    const uint query_offset = first_row * row_stride + block.y * width;
    const uint kv_head = block.y / (shape.query_heads / shape.kv_heads);
    const uint cache_offset = kv_head * shape.capacity_tokens * width;
    const uint query_position = shape.cached_tokens + first_row;
    const uint visible_keys = query_position + block_rows;
    const float scale = rsqrt(float(width));

    Attention attention;
    UNROLL for (uint tile = 0; tile < kDepthTiles; ++tile) {
        attention.query[tile] =
            load_queries(q + query_offset + tile * kTileSide, row_stride, held, block_rows) * scale;
    }
    UNROLL for (uint tile = 0; tile < kValueTiles; ++tile) {
        attention.attended[tile] = 0;
    }
    attention.largest = -MAXFLOAT;
    attention.total = 0;

    uint first_key = 0;
    for (; first_key + kKeyStep <= visible_keys; first_key += kKeyStep) {
        attention.add_keys<false>(k + cache_offset, v + cache_offset,
                                  CachedRows{width, first_key, pages}, held, kKeyStep,
                                  query_position);
    }
    if (first_key < visible_keys) {
        attention.add_keys<true>(k + cache_offset, v + cache_offset,
                                 CachedRows{width, first_key, pages}, held,
                                 visible_keys - first_key, query_position);
    }

    UNROLL for (uint slot = 0; slot < kRowSlots; ++slot) {
        const uint row = held.row_at(slot);
        if (row >= block_rows) {
            continue;
        }
        const float normalizer = 1 / attention.total[slot];
        device stored* output_row = output + query_offset + row * row_stride;
        UNROLL for (uint tile = 0; tile < kValueTiles; ++tile) {
            UNROLL for (uint index = 0; index < kWideColumns; ++index) {
                output_row[tile * kKeyStep + held_values.column_at(index)] =
                    stored(attention.attended[tile][slot * kWideColumns + index] * normalizer);
            }
        }
    }
}

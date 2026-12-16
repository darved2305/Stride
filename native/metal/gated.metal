constant uint kFragmentSide = 16;
constant uint kFragmentValues = kFragmentSide * kFragmentSide / 32;
constant uint kFragmentColumns = 4;
constant uint kFragmentRows = kFragmentValues / kFragmentColumns;
constant uint kGateFragments = 2;
constant uint kGateSide = kGateFragments * kFragmentSide;
constant uint kGateHalves = 2;
constant uint kWeightTileStride = kGateSide + 8;

typedef vec<half, kFragmentValues> HalfFragment;
typedef vec<float, kFragmentValues> FloatFragment;

struct GatedShape {
    uint rows;
    uint inputs;
    uint outputs;
};

struct HeldFragment {
    uint row;
    uint column;

    HeldFragment(uint lane)
        : row((lane / 4 & 4) + lane / 2 % 4), column((lane / 4 & 2) * 4 + lane % 2 * 4) {}

    uint row_at(uint index) const { return row + index * 8; }
};

inline void set_columns(thread HalfFragment& held_values, uint row, half4 values) {
    UNROLL for (uint column = 0; column < kFragmentColumns; ++column) {
        held_values[row * kFragmentColumns + column] = values[column];
    }
}

inline void multiply_fragments(thread FloatFragment& first_total,
                               thread FloatFragment& second_total, HalfFragment left,
                               HalfFragment first_right, HalfFragment second_right) {
    constexpr auto descriptor = mpp::tensor_ops::matmul2d_descriptor(
        kFragmentSide, 2 * kFragmentSide, kFragmentSide, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<descriptor, execution_simdgroup> operation;
    auto left_input = operation.template get_left_input_cooperative_tensor<half, half, float>();
    auto right_input = operation.template get_right_input_cooperative_tensor<half, half, float>();
    auto destination =
        operation.template get_destination_cooperative_tensor<decltype(left_input),
                                                              decltype(right_input), float>();
    UNROLL for (uint index = 0; index < kFragmentValues; ++index) {
        left_input[index] = left[index];
        right_input[index] = first_right[index];
        right_input[kFragmentValues + index] = second_right[index];
        destination[index] = first_total[index];
        destination[kFragmentValues + index] = second_total[index];
    }
    operation.run(left_input, right_input, destination);
    UNROLL for (uint index = 0; index < kFragmentValues; ++index) {
        first_total[index] = destination[index];
        second_total[index] = destination[kFragmentValues + index];
    }
}

struct GatedTile {
    HeldFragment held;
    uint first_row;
    uint first_output;
    FloatFragment totals[kGateFragments][kGateHalves][kGateFragments];

    GatedTile(uint lane, uint row, uint output)
        : held(lane), first_row(row), first_output(output) {
        UNROLL for (uint down = 0; down < kGateFragments; ++down) {
            UNROLL for (uint part = 0; part < kGateHalves; ++part) {
                UNROLL for (uint across = 0; across < kGateFragments; ++across) {
                    totals[down][part][across] = 0;
                }
            }
        }
    }

    template <typename LoadWeights>
    void add(device const half* x, constant GatedShape& shape, uint first_input,
             LoadWeights load_weights) thread {
        HalfFragment inputs[kGateFragments][kGateFragments];
        UNROLL for (uint down = 0; down < kGateFragments; ++down) {
            UNROLL for (uint index = 0; index < kFragmentRows; ++index) {
                const uint row = first_row + down * kFragmentSide + held.row_at(index);
                UNROLL for (uint deep = 0; deep < kGateFragments; ++deep) {
                    const uint input = first_input + deep * kFragmentSide + held.column;
                    const half4 values =
                        row < shape.rows
                            ? half4(*reinterpret_cast<device const packed_half4*>(
                                  x + row * shape.inputs + input))
                            : half4(0);
                    set_columns(inputs[down][deep], index, values);
                }
            }
        }
        UNROLL for (uint part = 0; part < kGateHalves; ++part) {
            HalfFragment weights[kGateFragments][kGateFragments];
            UNROLL for (uint across = 0; across < kGateFragments; ++across) {
                UNROLL for (uint index = 0; index < kFragmentRows; ++index) {
                    const uint output = across * kFragmentSide + held.row_at(index);
                    UNROLL for (uint deep = 0; deep < kGateFragments; ++deep) {
                        set_columns(weights[across][deep], index,
                                    load_weights(part, output, deep * kFragmentSide + held.column));
                    }
                }
            }
            UNROLL for (uint down = 0; down < kGateFragments; ++down) {
                UNROLL for (uint deep = 0; deep < kGateFragments; ++deep) {
                    multiply_fragments(totals[down][part][0], totals[down][part][1],
                                       inputs[down][deep], weights[0][deep], weights[1][deep]);
                }
            }
        }
    }

    void store(device half* activated, constant GatedShape& shape) const thread {
        UNROLL for (uint down = 0; down < kGateFragments; ++down) {
            UNROLL for (uint index = 0; index < kFragmentRows; ++index) {
                const uint row = first_row + down * kFragmentSide + held.row_at(index);
                if (row >= shape.rows) {
                    continue;
                }
                UNROLL for (uint across = 0; across < kGateFragments; ++across) {
                    UNROLL for (uint column = 0; column < kFragmentColumns; ++column) {
                        const uint output =
                            first_output + across * kFragmentSide + held.column + column;
                        const uint element = index * kFragmentColumns + column;
                        const float gate = totals[down][0][across][element];
                        const float up = totals[down][1][across][element];
                        const float decay = exp(-fabs(gate));
                        if (output < shape.outputs) {
                            activated[row * shape.outputs + output] =
                                half(select(gate * decay, gate, gate >= 0) / (1 + decay) * up);
                        }
                    }
                }
            }
        }
    }
};

kernel void project_gated(device const half* x [[buffer(0)]],
                          device const half* gate_up [[buffer(1)]],
                          device half* activated [[buffer(2)]],
                          constant GatedShape& shape [[buffer(3)]],
                          uint2 position [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    GatedTile tile(lane, position.y * kGateSide, position.x * kGateSide);
    for (uint first_input = 0; first_input < shape.inputs; first_input += kGateSide) {
        tile.add(x, shape, first_input, [&](uint part, uint row, uint input) {
            const uint output = tile.first_output + row;
            return output < shape.outputs
                       ? half4(*reinterpret_cast<device const packed_half4*>(
                             gate_up + (part * shape.outputs + output) * shape.inputs +
                             first_input + input))
                       : half4(0);
        });
    }
    tile.store(activated, shape);
}

kernel void project_gated_int8(device const half* x [[buffer(0)]],
                               device const char* gate_up [[buffer(1)]],
                               device half* activated [[buffer(2)]],
                               constant GatedShape& shape [[buffer(3)]],
                               device const half* scales [[buffer(4)]],
                               threadgroup half* weights [[threadgroup(0)]],
                               uint2 position [[threadgroup_position_in_grid]],
                               uint group [[simdgroup_index_in_threadgroup]],
                               uint groups [[simdgroups_per_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint lanes [[threads_per_simdgroup]]) {
    GatedTile tile(lane, (position.y * groups + group) * kGateSide, position.x * kGateSide);
    const uint scale_columns = (shape.inputs + QUANTIZED_GROUP - 1) / QUANTIZED_GROUP;
    const uint threads = groups * lanes;
    constexpr uint tile_vectors = kGateHalves * kGateSide * kGateSide / 4;
    for (uint first_input = 0; first_input < shape.inputs; first_input += kGateSide) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint index = group * lanes + lane; index < tile_vectors; index += threads) {
            const uint tile_row = index / (kGateSide / 4);
            const uint input = index % (kGateSide / 4) * 4;
            const uint output = tile.first_output + tile_row % kGateSide;
            const uint row = tile_row / kGateSide * shape.outputs + output;
            half4 values = 0;
            if (output < shape.outputs) {
                const half scale =
                    scales[row * scale_columns + first_input / QUANTIZED_GROUP];
                values = half4(char4(*reinterpret_cast<device const packed_char4*>(
                             gate_up + row * shape.inputs + first_input + input))) *
                         scale;
            }
            *reinterpret_cast<threadgroup packed_half4*>(weights + tile_row * kWeightTileStride +
                                                         input) = values;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tile.first_row >= shape.rows) {
            continue;
        }
        tile.add(x, shape, first_input, [&](uint part, uint row, uint input) {
            return half4(*reinterpret_cast<threadgroup const packed_half4*>(
                weights + (part * kGateSide + row) * kWeightTileStride + input));
        });
    }
    tile.store(activated, shape);
}

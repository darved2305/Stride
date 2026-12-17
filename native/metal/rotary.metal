constant uint kHalfHead = HEAD_VECTORS * 2;
constant uint kPairTiles = ROTARY_PAIRS / kFragmentSide;

#if ROTARY_INT8
typedef char4 RotaryWeight;
#else
typedef half4 RotaryWeight;
#endif

inline half4 rotary_weight(device const RotaryWeight* weight, device const half* scales,
                           uint index) {
#if ROTARY_INT8
    return half4(weight[index / 4]) * scales[index / QUANTIZED_GROUP];
#else
    return weight[index / 4];
#endif
}

inline uint first_channel(uint pair) {
    return pair / kHalfHead * 2 * kHalfHead + pair % kHalfHead;
}

kernel void project_rotary(device const half4* x [[buffer(0)]],
                           device const RotaryWeight* weight [[buffer(1)]],
                           device const half* scales [[buffer(2)]],
                           device const half* bias [[buffer(3)]],
                           device const float* cosines [[buffer(4)]],
                           device const float* sines [[buffer(5)]],
                           device float* output [[buffer(6)]],
                           constant GatedShape& shape [[buffer(7)]],
                           uint2 tile [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const HeldFragment held(lane);
    const uint start = tile.y * kGateSide;
    const uint first = first_channel(tile.x * ROTARY_PAIRS);
    FloatFragment sum[kGateFragments][kPairTiles][2] = {};
    for (uint k = 0; k < shape.inputs; k += kGateSide) {
        HalfFragment inputs[kGateFragments][kGateFragments];
        UNROLL for (uint i = 0; i < kGateFragments; ++i) {
            UNROLL for (uint h = 0; h < kFragmentRows; ++h) {
                const uint row = min(start + i * kFragmentSide + held.row_at(h), shape.rows - 1);
                UNROLL for (uint d = 0; d < kGateFragments; ++d) {
                    const uint offset = row * shape.inputs + k + d * kFragmentSide + held.column;
                    set_columns(inputs[i][d], h, x[offset / 4]);
                }
            }
        }
        UNROLL for (uint j = 0; j < kPairTiles; ++j) {
            HalfFragment weights[2][kGateFragments];
            UNROLL for (uint side = 0; side < 2; ++side) {
                UNROLL for (uint h = 0; h < kFragmentRows; ++h) {
                    const uint row = first + j * kFragmentSide + side * kHalfHead + held.row_at(h);
                    UNROLL for (uint d = 0; d < kGateFragments; ++d) {
                        const uint offset = row * shape.inputs + k + d * kFragmentSide + held.column;
                        set_columns(weights[side][d], h, rotary_weight(weight, scales, offset));
                    }
                }
            }
            UNROLL for (uint i = 0; i < kGateFragments; ++i) {
                UNROLL for (uint d = 0; d < kGateFragments; ++d) {
                    multiply_fragments(sum[i][j][0], sum[i][j][1], inputs[i][d],
                                       weights[0][d], weights[1][d]);
                }
            }
        }
    }
    UNROLL for (uint i = 0; i < kGateFragments; ++i) {
        UNROLL for (uint h = 0; h < kFragmentRows; ++h) {
            const uint row = start + i * kFragmentSide + held.row_at(h);
            if (row >= shape.rows) {
                continue;
            }
            UNROLL for (uint j = 0; j < kPairTiles; ++j) {
                UNROLL for (uint c = 0; c < kFragmentColumns; ++c) {
                    const uint channel = first + j * kFragmentSide + held.column + c;
                    const uint index = h * kFragmentColumns + c;
                    const float a = sum[i][j][0][index] + float(bias[channel]);
                    const float b = sum[i][j][1][index] + float(bias[channel + kHalfHead]);
                    const uint angle = row * kHalfHead + channel % kHalfHead;
                    const uint target = row * shape.outputs + channel;
                    output[target] = a * cosines[angle] - b * sines[angle];
                    output[target + kHalfHead] = a * sines[angle] + b * cosines[angle];
                }
            }
        }
    }
}

kernel void decode_rotary(device const half4* x [[buffer(0)]],
                          device const RotaryWeight* weight [[buffer(1)]],
                          device const half* scales [[buffer(2)]],
                          device const half* bias [[buffer(3)]],
                          device const float* cosines [[buffer(4)]],
                          device const float* sines [[buffer(5)]],
                          device float* output [[buffer(6)]],
                          constant GatedShape& shape [[buffer(7)]],
                          uint thread_id [[thread_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint lanes [[threads_per_simdgroup]]) {
    const uint pair = thread_id / lanes;
    const uint first = first_channel(pair);
    if (first >= shape.outputs) {
        return;
    }
    float2 total = 0;
    for (uint k = lane * 4; k < shape.inputs; k += lanes * 4) {
        const half4 input = x[k / 4];
        UNROLL for (uint side = 0; side < 2; ++side) {
            const uint index = (first + side * kHalfHead) * shape.inputs + k;
            const half4 values = rotary_weight(weight, scales, index);
#if ROTARY_INT8
            total[side] += float(dot(input, values));
#else
            total[side] += dot(float4(input), float4(values));
#endif
        }
    }
    total = simd_sum(total);
    if (lane == 0) {
        const float a = total.x + float(bias[first]);
        const float b = total.y + float(bias[first + kHalfHead]);
        const uint angle = pair % kHalfHead;
        output[first] = a * cosines[angle] - b * sines[angle];
        output[first + kHalfHead] = a * sines[angle] + b * cosines[angle];
    }
}

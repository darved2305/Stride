uint scales_per_row(uint inputs) {
    return (inputs + QUANTIZED_GROUP - 1) / QUANTIZED_GROUP;
}

kernel void embed_int8(device const uint* ids [[buffer(0)]],
                       device const char* table [[buffer(1)]],
                       device const half* scales [[buffer(2)]],
                       device float* hidden [[buffer(3)]],
                       constant uint& channels [[buffer(4)]],
                       uint2 position [[thread_position_in_grid]]) {
    const uint id = ids[position.y];
    const float scale =
        float(scales[id * scales_per_row(channels) + position.x / QUANTIZED_GROUP]);
    hidden[position.y * channels + position.x] =
        float(table[id * channels + position.x]) * scale;
}

kernel void expand_int8(device const char* weight [[buffer(0)]],
                        device const half* scales [[buffer(1)]],
                        device half* expanded [[buffer(2)]],
                        constant uint& inputs [[buffer(3)]],
                        uint2 position [[thread_position_in_grid]]) {
    const uint index = position.y * inputs + position.x;
    const half scale =
        scales[position.y * scales_per_row(inputs) + position.x / QUANTIZED_GROUP];
    expanded[index] = half(weight[index]) * scale;
}

kernel void project_rows_int8(device const stored* x [[buffer(0)]],
                              device const char* weight [[buffer(1)]],
                              device const half* scales [[buffer(2)]],
                              device float* y [[buffer(3)]],
                              constant ProjectionShape& shape [[buffer(4)]],
                              uint tile [[threadgroup_position_in_grid]],
                              uint group [[simdgroup_index_in_threadgroup]],
                              uint groups [[simdgroups_per_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint lanes [[threads_per_simdgroup]]) {
    const uint output = tile * groups + group;
    if (output >= shape.outputs) {
        return;
    }
    const uint inputs = shape.inputs;
    const uint vectors = inputs / 4;
    device const char* weight_row = weight + output * inputs;
    device const half* row_scales = scales + output * scales_per_row(inputs);
    device const packed_char4* weight_vectors =
        reinterpret_cast<device const packed_char4*>(weight_row);
    float totals[MAX_DIRECT_ROWS];
    for (uint row = 0; row < kScoredRows; ++row) {
        totals[row] = 0;
    }
    for (uint index = lane; index < vectors; index += lanes) {
        const vec<stored, 4> values = vec<stored, 4>(char4(weight_vectors[index])) *
                                      stored(row_scales[index * 4 / QUANTIZED_GROUP]);
        for (uint row = 0; row < kScoredRows; ++row) {
            device const packed_vec<stored, 4>* x_vectors =
                reinterpret_cast<device const packed_vec<stored, 4>*>(x + row * inputs);
            totals[row] += float(dot(values, vec<stored, 4>(x_vectors[index])));
        }
    }
    for (uint input = vectors * 4 + lane; input < inputs; input += lanes) {
        const float value =
            float(weight_row[input]) * float(row_scales[input / QUANTIZED_GROUP]);
        for (uint row = 0; row < kScoredRows; ++row) {
            totals[row] += value * float(x[row * inputs + input]);
        }
    }
    for (uint row = 0; row < kScoredRows; ++row) {
        const float total = simd_sum(totals[row]);
        if (lane == 0) {
            y[row * shape.outputs + output] = total;
        }
    }
}

kernel void rms_norm(device const float* x [[buffer(0)]],
                     device const stored* gain [[buffer(1)]],
                     device stored* y [[buffer(2)]],
                     constant uint& channels [[buffer(3)]],
                     constant float& epsilon [[buffer(4)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]],
                     uint lanes [[threads_per_threadgroup]]) {
    device const float* input = x + row * channels;
    device stored* output = y + row * channels;
    device const packed_float4* input_vectors =
        reinterpret_cast<device const packed_float4*>(input);
    device const packed_vec<stored, 4>* gain_vectors =
        reinterpret_cast<device const packed_vec<stored, 4>*>(gain);
    device packed_vec<stored, 4>* output_vectors =
        reinterpret_cast<device packed_vec<stored, 4>*>(output);
    const uint vectors = channels / 4;
    float square_sum = 0;
    for (uint index = lane; index < vectors; index += lanes) {
        const float4 values = float4(input_vectors[index]);
        square_sum += dot(values, values);
    }
    for (uint channel = vectors * 4 + lane; channel < channels; channel += lanes) {
        square_sum += input[channel] * input[channel];
    }
    const float scale = rsqrt(simd_sum(square_sum) / float(channels) + epsilon);
    for (uint index = lane; index < vectors; index += lanes) {
        const float4 values =
            float4(input_vectors[index]) * scale * float4(gain_vectors[index]);
        output_vectors[index] = packed_vec<stored, 4>(vec<stored, 4>(values));
    }
    for (uint channel = vectors * 4 + lane; channel < channels; channel += lanes) {
        output[channel] = stored(input[channel] * scale * float(gain[channel]));
    }
}

float row_product(device const stored* row, device const stored* x, uint inputs, uint lane,
                  uint lanes) {
    device const packed_vec<stored, 4>* row_vectors =
        reinterpret_cast<device const packed_vec<stored, 4>*>(row);
    device const packed_vec<stored, 4>* x_vectors =
        reinterpret_cast<device const packed_vec<stored, 4>*>(x);
    const uint vectors = inputs / 4;
    float total = 0;
    for (uint index = lane; index < vectors; index += lanes) {
        total += dot(float4(row_vectors[index]), float4(x_vectors[index]));
    }
    for (uint input = vectors * 4 + lane; input < inputs; input += lanes) {
        total += float(row[input]) * float(x[input]);
    }
    return simd_sum(total);
}

kernel void project_row(device const stored* x [[buffer(0)]],
                        device const stored* weight [[buffer(1)]],
                        device float* y [[buffer(2)]],
                        constant ProjectionShape& shape [[buffer(3)]],
                        uint tile [[threadgroup_position_in_grid]],
                        uint group [[simdgroup_index_in_threadgroup]],
                        uint groups [[simdgroups_per_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint lanes [[threads_per_simdgroup]]) {
    const uint output = tile * groups + group;
    if (output >= shape.outputs) {
        return;
    }
    const float product =
        row_product(weight + output * shape.inputs, x, shape.inputs, lane, lanes);
    if (lane == 0) {
        y[output] = product;
    }
}

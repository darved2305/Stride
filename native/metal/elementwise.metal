kernel void embed(device const uint* ids [[buffer(0)]],
                  device const stored* table [[buffer(1)]],
                  device float* hidden [[buffer(2)]],
                  constant uint& channels [[buffer(3)]],
                  uint2 position [[thread_position_in_grid]]) {
    hidden[position.y * channels + position.x] =
        float(table[ids[position.y] * channels + position.x]);
}

kernel void add_bias(device float* values [[buffer(0)]],
                     device const stored* bias [[buffer(1)]],
                     constant uint& channels [[buffer(2)]],
                     uint2 position [[thread_position_in_grid]]) {
    values[position.y * channels + position.x] += float(bias[position.x]);
}

kernel void silu_product(device const packed_float4* gate [[buffer(0)]],
                         device const packed_float4* up [[buffer(1)]],
                         device packed_vec<stored, 4>* activated [[buffer(2)]],
                         uint index [[thread_position_in_grid]]) {
    const float4 x = float4(gate[index]);
    const float4 decay = exp(-fabs(x));
    const float4 values = select(x * decay, x, x >= 0) / (1 + decay) * float4(up[index]);
    activated[index] = packed_vec<stored, 4>(vec<stored, 4>(values));
}

kernel void add_residual(device float* hidden [[buffer(0)]],
                         device const float* delta [[buffer(1)]],
                         device atomic_uint* first_nonfinite_layer [[buffer(2)]],
                         constant uint& layer [[buffer(3)]],
                         uint index [[thread_position_in_grid]]) {
    const float sum = hidden[index] + delta[index];
    hidden[index] = sum;
    if (!isfinite(sum)) {
        atomic_fetch_min_explicit(first_nonfinite_layer, layer, memory_order_relaxed);
    }
}

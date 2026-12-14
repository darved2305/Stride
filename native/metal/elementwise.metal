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

template <typename Input, bool kStoredInput>
kernel void silu_product(device const Input* gate_up [[buffer(0)]],
                         device stored* activated [[buffer(1)]],
                         constant uint& width [[buffer(2)]],
                         uint2 position [[thread_position_in_grid]]) {
    device const Input* row = gate_up + position.y * 2 * width;
    const float x = float(row[position.x]);
    const float decay = exp(-fabs(x));
    const float value = select(x * decay, x, x >= 0) / (1 + decay) * float(row[width + position.x]);
    activated[position.y * width + position.x] = stored(value);
}

template [[host_name("silu_product")]] kernel void silu_product<float, false>(
    device const float*, device stored*, constant uint&, uint2);
template [[host_name("silu_product_stored")]] kernel void silu_product<stored, true>(
    device const stored*, device stored*, constant uint&, uint2);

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

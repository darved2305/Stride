kernel void rotate(device float* heads [[buffer(0)]],
                   device const float* cosines [[buffer(1)]],
                   device const float* sines [[buffer(2)]],
                   constant uint& channels [[buffer(3)]],
                   constant uint& half_width [[buffer(4)]],
                   uint2 position [[thread_position_in_grid]]) {
    const uint head = position.x / half_width;
    const uint pair = position.x % half_width;
    device float* first = heads + position.y * channels + head * 2 * half_width + pair;
    device float* second = first + half_width;
    const float cosine = cosines[position.y * half_width + pair];
    const float sine = sines[position.y * half_width + pair];
    const float a = *first;
    const float b = *second;
    *first = a * cosine - b * sine;
    *second = a * sine + b * cosine;
}

uint cache_index(uint2 position, constant AttentionShape& shape, device const uint* pages) {
    const uint head = position.x / shape.head_width;
    const uint channel = position.x % shape.head_width;
    const uint token = stored_row(pages, shape.cached_tokens + position.y);
    return (head * shape.capacity_tokens + token) * shape.head_width + channel;
}

kernel void append_keys_and_values(device const float* k [[buffer(0)]],
                                   device const float* v [[buffer(1)]],
                                   device float* cached_keys [[buffer(2)]],
                                   device stored* cached_values [[buffer(3)]],
                                   constant AttentionShape& shape [[buffer(4)]],
                                   device const uint* pages [[buffer(6), function_constant(kPaged)]],
                                   uint2 position [[thread_position_in_grid]]) {
    const uint source = position.y * shape.kv_heads * shape.head_width + position.x;
    const uint destination = cache_index(position, shape, pages);
    cached_keys[destination] = k[source];
    cached_values[destination] = stored(v[source]);
}

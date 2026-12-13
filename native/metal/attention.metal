kernel void attend_rows(device const float* q [[buffer(0)]],
                        device const float* k [[buffer(1)]],
                        device const stored* v [[buffer(2)]],
                        device stored* output [[buffer(3)]],
                        constant AttentionShape& shape [[buffer(4)]],
                        threadgroup float* largest_scores [[threadgroup(0)]],
                        threadgroup float* normalizers [[threadgroup(1)]],
                        threadgroup float4* weighted_values [[threadgroup(2)]],
                        uint2 position [[threadgroup_position_in_grid]],
                        uint thread_index [[thread_index_in_threadgroup]],
                        uint2 group_size [[threads_per_threadgroup]],
                        uint group [[simdgroup_index_in_threadgroup]],
                        uint groups [[simdgroups_per_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint width = HEAD_VECTORS * 4;
    const uint threads = group_size.x;
    const uint query_head = position.x;
    const uint row = position.y;
    const uint query_offset = (row * shape.query_heads + query_head) * width;
    const uint kv_head = query_head / (shape.query_heads / shape.kv_heads);
    const uint cache_offset = kv_head * shape.capacity_tokens * width;
    device const packed_float4* query =
        reinterpret_cast<device const packed_float4*>(q + query_offset);
    device const packed_float4* keys =
        reinterpret_cast<device const packed_float4*>(k + cache_offset);
    device const packed_vec<stored, 4>* values =
        reinterpret_cast<device const packed_vec<stored, 4>*>(v + cache_offset);
    const uint visible_keys = shape.cached_tokens + row + 1;
    const float scale = rsqrt(float(width));

    float4 scaled_query[HEAD_VECTORS];
    float4 weighted[HEAD_VECTORS];
    for (uint index = 0; index < HEAD_VECTORS; ++index) {
        scaled_query[index] = float4(query[index]) * scale;
        weighted[index] = 0;
    }
    float largest = -MAXFLOAT;
    float normalizer = 0;
    for (uint key = thread_index; key < visible_keys; key += threads) {
        device const packed_float4* key_vectors = keys + key * HEAD_VECTORS;
        device const packed_vec<stored, 4>* value_vectors = values + key * HEAD_VECTORS;
        float score = 0;
        for (uint index = 0; index < HEAD_VECTORS; ++index) {
            score += dot(scaled_query[index], float4(key_vectors[index]));
        }
        const float merged = max(largest, score);
        const float rescale = exp(largest - merged);
        const float weight = exp(score - merged);
        normalizer = rescale * normalizer + weight;
        for (uint index = 0; index < HEAD_VECTORS; ++index) {
            weighted[index] = rescale * weighted[index] + weight * float4(value_vectors[index]);
        }
        largest = merged;
    }

    const float group_largest = simd_max(largest);
    const float group_rescale = exp(largest - group_largest);
    const float group_normalizer = simd_sum(normalizer * group_rescale);
    for (uint index = 0; index < HEAD_VECTORS; ++index) {
        const float4 sum = simd_sum(weighted[index] * group_rescale);
        if (lane == 0) {
            weighted_values[group * HEAD_VECTORS + index] = sum;
        }
    }
    if (lane == 0) {
        largest_scores[group] = group_largest;
        normalizers[group] = group_normalizer;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint index = thread_index; index < HEAD_VECTORS; index += threads) {
        float merged = -MAXFLOAT;
        for (uint part = 0; part < groups; ++part) {
            merged = max(merged, largest_scores[part]);
        }
        float total = 0;
        float4 sum = 0;
        for (uint part = 0; part < groups; ++part) {
            const float rescale = exp(largest_scores[part] - merged);
            total += normalizers[part] * rescale;
            sum += weighted_values[part * HEAD_VECTORS + index] * rescale;
        }
        reinterpret_cast<device packed_vec<stored, 4>*>(output + query_offset)[index] =
            packed_vec<stored, 4>(vec<stored, 4>(sum / total));
    }
}

kernel void split_queries(device const float* q [[buffer(0)]],
                          device float* heads [[buffer(1)]],
                          constant AttentionShape& shape [[buffer(2)]],
                          uint2 position [[thread_position_in_grid]],
                          uint2 grid [[threads_per_grid]]) {
    const uint head = position.x / shape.head_width;
    const uint channel = position.x % shape.head_width;
    heads[(head * grid.y + position.y) * shape.head_width + channel] =
        q[position.y * grid.x + position.x] * rsqrt(float(shape.head_width));
}

kernel void causal_weights(device const float* scores [[buffer(0)]],
                           device stored* weights [[buffer(1)]],
                           device float* totals [[buffer(2)]],
                           constant AttentionShape& shape [[buffer(3)]],
                           constant uint& rows [[buffer(4)]],
                           uint score_row [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_threadgroup]],
                           uint lanes [[threads_per_threadgroup]]) {
    const uint keys = shape.cached_tokens + rows;
    const uint visible_keys = shape.cached_tokens + score_row % rows + 1;
    device const float* row_scores = scores + score_row * keys;
    device stored* row_weights = weights + score_row * keys;
    device const packed_float4* score_vectors =
        reinterpret_cast<device const packed_float4*>(row_scores);
    device packed_vec<stored, 4>* weight_vectors =
        reinterpret_cast<device packed_vec<stored, 4>*>(row_weights);
    const uint visible_vectors = visible_keys / 4;

    float4 largest_vector = -MAXFLOAT;
    for (uint index = lane; index < visible_vectors; index += lanes) {
        largest_vector = max(largest_vector, float4(score_vectors[index]));
    }
    float largest = max(max(largest_vector.x, largest_vector.y),
                        max(largest_vector.z, largest_vector.w));
    for (uint key = visible_vectors * 4 + lane; key < visible_keys; key += lanes) {
        largest = max(largest, row_scores[key]);
    }
    largest = simd_max(largest);

    float4 total_vector = 0;
    for (uint index = lane; index < visible_vectors; index += lanes) {
        const float4 weight = exp(float4(score_vectors[index]) - largest);
        total_vector += weight;
        weight_vectors[index] = packed_vec<stored, 4>(vec<stored, 4>(weight));
    }
    float total = dot(total_vector, float4(1));
    for (uint key = visible_vectors * 4 + lane; key < keys; key += lanes) {
        const float weight = key < visible_keys ? exp(row_scores[key] - largest) : 0;
        total += weight;
        row_weights[key] = stored(weight);
    }
    total = simd_sum(total);
    if (lane == 0) {
        totals[score_row] = total;
    }
}

kernel void join_heads(device const float* heads [[buffer(0)]],
                       device const float* totals [[buffer(1)]],
                       device stored* output [[buffer(2)]],
                       constant AttentionShape& shape [[buffer(3)]],
                       uint2 position [[thread_position_in_grid]],
                       uint2 grid [[threads_per_grid]]) {
    const uint head = position.x / shape.head_width;
    const uint channel = position.x % shape.head_width;
    const uint row = head * grid.y + position.y;
    output[position.y * grid.x + position.x] =
        stored(heads[row * shape.head_width + channel] / totals[row]);
}

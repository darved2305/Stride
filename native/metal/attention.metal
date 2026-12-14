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

constant uint kHeadTiles = HEAD_VECTORS * 4 >= kMatrixSide ? HEAD_VECTORS * 4 / kMatrixSide : 1;

kernel void attend_prompt(device const float* q [[buffer(0)]],
                          device const float* k [[buffer(1)]],
                          device const stored* v [[buffer(2)]],
                          device stored* output [[buffer(3)]],
                          constant AttentionShape& shape [[buffer(4)]],
                          constant uint& rows [[buffer(5)]],
                          threadgroup float* memory [[threadgroup(0)]],
                          uint2 block [[threadgroup_position_in_grid]],
                          uint2 blocks [[threadgroups_per_grid]],
                          uint2 thread_position [[thread_position_in_threadgroup]],
                          uint2 group_size [[threads_per_threadgroup]],
                          uint group [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint lanes [[threads_per_simdgroup]]) {
    const uint width = kHeadTiles * kMatrixSide;
    const uint thread_index = thread_position.x;
    const uint threads = group_size.x;
    const uint heads_per_group = shape.query_heads / shape.kv_heads;
    const uint kv_head = block.y;
    const uint query_head = kv_head * heads_per_group + group % heads_per_group;
    const uint group_row = group / heads_per_group * kMatrixSide;
    const uint first_row = (blocks.x - 1 - block.x) * PROMPT_QUERY_BLOCK;
    const uint cache_offset = kv_head * shape.capacity_tokens * width;
    const uint row_stride = shape.query_heads * width;
    threadgroup float* key_tile = memory;
    threadgroup float* value_tile = key_tile + PROMPT_KEY_BLOCK * width;
    threadgroup float* scores =
        value_tile + PROMPT_KEY_BLOCK * width + group * (kMatrixSide * PROMPT_KEY_BLOCK + kMatrixElements);
    threadgroup float* diagonal = scores + kMatrixSide * PROMPT_KEY_BLOCK;

    const uint lanes_per_row = lanes / kMatrixSide;
    const uint row_in_group = lane / lanes_per_row;
    const uint columns_per_lane = PROMPT_KEY_BLOCK / lanes_per_row;
    const uint first_column = lane % lanes_per_row * columns_per_lane;
    const uint query_position = shape.cached_tokens + first_row + group_row + row_in_group;
    const uint visible_keys = shape.cached_tokens + min(first_row + PROMPT_QUERY_BLOCK, rows);

    for (uint index = lane; index < kMatrixElements; index += lanes) {
        diagonal[index] = index % (kMatrixSide + 1) == 0 ? rsqrt(float(width)) : 0;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 scale_rows;
    simdgroup_load(scale_rows, diagonal, kMatrixSide);
    device const float* query_rows = q + (first_row + group_row) * row_stride + query_head * width;
    simdgroup_float8x8 query[kHeadTiles];
    simdgroup_float8x8 attended[kHeadTiles];
    for (uint tile = 0; tile < kHeadTiles; ++tile) {
        simdgroup_float8x8 loaded;
        simdgroup_load(loaded, query_rows + tile * kMatrixSide, row_stride);
        simdgroup_multiply(query[tile], scale_rows, loaded);
        attended[tile] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    }
    float largest = -MAXFLOAT;
    float total = 0;

    for (uint first_key = 0; first_key < visible_keys; first_key += PROMPT_KEY_BLOCK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint index = thread_index; index < PROMPT_KEY_BLOCK * width; index += threads) {
            const uint key = first_key + index / width;
            const uint source = cache_offset + key * width + index % width;
            const bool present = key < visible_keys;
            key_tile[index] = present ? k[source] : 0;
            value_tile[index] = present ? float(v[source]) : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint block_column = 0; block_column < PROMPT_KEY_BLOCK / kMatrixSide; ++block_column) {
            simdgroup_float8x8 block_scores = make_filled_simdgroup_matrix<float, 8, 8>(0);
            for (uint tile = 0; tile < kHeadTiles; ++tile) {
                simdgroup_float8x8 transposed_keys;
                simdgroup_load(transposed_keys,
                               key_tile + block_column * kMatrixSide * width + tile * kMatrixSide, width, 0, true);
                simdgroup_multiply_accumulate(block_scores, query[tile], transposed_keys,
                                              block_scores);
            }
            simdgroup_store(block_scores, scores + block_column * kMatrixSide, PROMPT_KEY_BLOCK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float* row_scores = scores + row_in_group * PROMPT_KEY_BLOCK;
        float block_largest = largest;
        for (uint column = first_column; column < first_column + columns_per_lane; ++column) {
            if (first_key + column <= query_position) {
                block_largest = max(block_largest, row_scores[column]);
            }
        }
        for (uint offset = 1; offset < lanes_per_row; offset <<= 1) {
            block_largest = max(block_largest, simd_shuffle_xor(block_largest, offset));
        }
        float block_total = 0;
        for (uint column = first_column; column < first_column + columns_per_lane; ++column) {
            const float weight = first_key + column <= query_position
                                     ? exp(row_scores[column] - block_largest)
                                     : 0;
            row_scores[column] = weight;
            block_total += weight;
        }
        for (uint offset = 1; offset < lanes_per_row; offset <<= 1) {
            block_total += simd_shuffle_xor(block_total, offset);
        }
        const float rescale = exp(largest - block_largest);
        total = total * rescale + block_total;
        largest = block_largest;
        if (first_column == 0) {
            diagonal[row_in_group * (kMatrixSide + 1)] = rescale;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 rescale_rows;
        simdgroup_load(rescale_rows, diagonal, kMatrixSide);
        for (uint tile = 0; tile < kHeadTiles; ++tile) {
            simdgroup_float8x8 scaled;
            simdgroup_multiply(scaled, rescale_rows, attended[tile]);
            attended[tile] = scaled;
        }
        for (uint block_column = 0; block_column < PROMPT_KEY_BLOCK / kMatrixSide; ++block_column) {
            simdgroup_float8x8 weights;
            simdgroup_load(weights, scores + block_column * kMatrixSide, PROMPT_KEY_BLOCK);
            for (uint tile = 0; tile < kHeadTiles; ++tile) {
                simdgroup_float8x8 values;
                simdgroup_load(values, value_tile + block_column * kMatrixSide * width + tile * kMatrixSide, width);
                simdgroup_multiply_accumulate(attended[tile], weights, values, attended[tile]);
            }
        }
    }

    if (first_column == 0) {
        diagonal[row_in_group * (kMatrixSide + 1)] = 1 / total;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 normalize;
    simdgroup_load(normalize, diagonal, kMatrixSide);
    for (uint tile = 0; tile < kHeadTiles; ++tile) {
        simdgroup_float8x8 normalized;
        simdgroup_multiply(normalized, normalize, attended[tile]);
        simdgroup_store(normalized, scores, kMatrixSide);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint index = lane; index < kMatrixElements; index += lanes) {
            const uint row = first_row + group_row + index / kMatrixSide;
            if (row < rows) {
                output[row * row_stride + query_head * width + tile * kMatrixSide + index % kMatrixSide] =
                    stored(scores[index]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void attend_rows(device const float* q [[buffer(0)]],
                        device const float* k [[buffer(1)]],
                        device const stored* v [[buffer(2)]],
                        device stored* output [[buffer(3)]],
                        constant AttentionShape& shape [[buffer(4)]],
                        device const uint* pages [[buffer(6), function_constant(kPaged)]],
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
        const uint first_vector = stored_row(pages, key) * HEAD_VECTORS;
        device const packed_float4* key_vectors = keys + first_vector;
        device const packed_vec<stored, 4>* value_vectors = values + first_vector;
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

typedef vec<float, 2> Fragment;

inline uint matrix_row(uint lane) {
    return (lane / 4 & 4) + lane / 2 % 4;
}

inline uint matrix_column(uint lane) {
    return (lane / 4 & 2) * 2 + lane % 2 * 2;
}

inline Fragment multiply_accumulate(Fragment left, Fragment right, Fragment total) {
    simdgroup_float8x8 left_matrix;
    simdgroup_float8x8 right_matrix;
    simdgroup_float8x8 total_matrix;
    simdgroup_float8x8 result;
    reinterpret_cast<thread Fragment&>(left_matrix.thread_elements()) = left;
    reinterpret_cast<thread Fragment&>(right_matrix.thread_elements()) = right;
    reinterpret_cast<thread Fragment&>(total_matrix.thread_elements()) = total;
    simdgroup_multiply_accumulate(result, left_matrix, right_matrix, total_matrix);
    return reinterpret_cast<thread Fragment&>(result.thread_elements());
}

inline float row_max(float value) {
    value = max(value, simd_shuffle_xor(value, 1));
    return max(value, simd_shuffle_xor(value, 8));
}

inline float row_sum(float value) {
    value += simd_shuffle_xor(value, 1);
    return value + simd_shuffle_xor(value, 8);
}

kernel void probe_matrix_layout(device float* elements [[buffer(0)]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint lanes [[threads_per_simdgroup]]) {
    threadgroup float values[kMatrixElements];
    for (uint index = lane; index < kMatrixElements; index += lanes) {
        values[index] = index;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 matrix;
    simdgroup_load(matrix, values, kMatrixSide);
    const Fragment held = reinterpret_cast<thread Fragment&>(matrix.thread_elements());
    elements[lane * 2] = held[0];
    elements[lane * 2 + 1] = held[1];
}

constant uint kKeyTiles = PROMPT_KEY_BLOCK / kMatrixSide;
constant uint kTileVectors = HEAD_VECTORS + TILE_PADDING_VECTORS;
constant uint kTileStride = kTileVectors * 4;

kernel void attend_prompt(device const float* q [[buffer(0)]],
                          device const float* k [[buffer(1)]],
                          device const stored* v [[buffer(2)]],
                          device stored* output [[buffer(3)]],
                          constant AttentionShape& shape [[buffer(4)]],
                          constant uint& rows [[buffer(5)]],
                          device const uint* pages [[buffer(6), function_constant(kPaged)]],
                          threadgroup float* memory [[threadgroup(0)]],
                          uint2 block [[threadgroup_position_in_grid]],
                          uint2 blocks [[threadgroups_per_grid]],
                          uint2 thread_position [[thread_position_in_threadgroup]],
                          uint2 group_size [[threads_per_threadgroup]],
                          uint group [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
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
    threadgroup float* value_tile = key_tile + PROMPT_KEY_BLOCK * kTileStride;
    threadgroup float4* key_vectors = reinterpret_cast<threadgroup float4*>(key_tile);
    threadgroup float4* value_vectors = reinterpret_cast<threadgroup float4*>(value_tile);
    device const packed_float4* k_vectors = reinterpret_cast<device const packed_float4*>(k);
    device const packed_vec<stored, 4>* v_vectors =
        reinterpret_cast<device const packed_vec<stored, 4>*>(v);

    const uint row_in_tile = matrix_row(lane);
    const uint column_in_tile = matrix_column(lane);
    const uint query_position = shape.cached_tokens + first_row + group_row + row_in_tile;
    const uint visible_keys = shape.cached_tokens + min(first_row + PROMPT_QUERY_BLOCK, rows);
    const float scale = rsqrt(float(width));

    device const float* query_row =
        q + (first_row + group_row + row_in_tile) * row_stride + query_head * width + column_in_tile;
    Fragment query[kHeadTiles];
    Fragment attended[kHeadTiles];
    for (uint tile = 0; tile < kHeadTiles; ++tile) {
        query[tile] = Fragment(query_row[tile * kMatrixSide], query_row[tile * kMatrixSide + 1]) *
                      scale;
        attended[tile] = Fragment(0);
    }
    threadgroup const float* key_lane = key_tile + column_in_tile * kTileStride + row_in_tile;
    threadgroup const float* value_lane = value_tile + row_in_tile * kTileStride + column_in_tile;
    float largest = -MAXFLOAT;
    float total = 0;

    for (uint first_key = 0; first_key < visible_keys; first_key += PROMPT_KEY_BLOCK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint index = thread_index; index < PROMPT_KEY_BLOCK * HEAD_VECTORS;
             index += threads) {
            const uint key_in_block = index / HEAD_VECTORS;
            const uint key = first_key + key_in_block;
            const bool present = key < visible_keys;
            const uint source_row = present ? stored_row(pages, key) : 0;
            const uint source = (cache_offset + source_row * width) / 4 + index % HEAD_VECTORS;
            const uint target = key_in_block * kTileVectors + index % HEAD_VECTORS;
            key_vectors[target] = present ? float4(k_vectors[source]) : float4(0);
            value_vectors[target] = present ? float4(v_vectors[source]) : float4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        Fragment scores[kKeyTiles];
        for (uint key_tile_index = 0; key_tile_index < kKeyTiles; ++key_tile_index) {
            scores[key_tile_index] = Fragment(0);
            threadgroup const float* keys = key_lane + key_tile_index * kMatrixSide * kTileStride;
            for (uint tile = 0; tile < kHeadTiles; ++tile) {
                const Fragment transposed_keys(keys[tile * kMatrixSide],
                                               keys[tile * kMatrixSide + kTileStride]);
                scores[key_tile_index] =
                    multiply_accumulate(query[tile], transposed_keys, scores[key_tile_index]);
            }
        }

        const uint first_column = first_key + column_in_tile;
        float block_largest = largest;
        for (uint key_tile_index = 0; key_tile_index < kKeyTiles; ++key_tile_index) {
            const uint column = first_column + key_tile_index * kMatrixSide;
            if (column <= query_position) {
                block_largest = max(block_largest, scores[key_tile_index][0]);
            }
            if (column + 1 <= query_position) {
                block_largest = max(block_largest, scores[key_tile_index][1]);
            }
        }
        block_largest = row_max(block_largest);
        float block_total = 0;
        for (uint key_tile_index = 0; key_tile_index < kKeyTiles; ++key_tile_index) {
            const uint column = first_column + key_tile_index * kMatrixSide;
            const Fragment weights(
                column <= query_position ? exp(scores[key_tile_index][0] - block_largest) : 0,
                column + 1 <= query_position ? exp(scores[key_tile_index][1] - block_largest) : 0);
            scores[key_tile_index] = weights;
            block_total += weights[0] + weights[1];
        }
        block_total = row_sum(block_total);
        const float rescale = exp(largest - block_largest);
        total = total * rescale + block_total;
        largest = block_largest;

        for (uint tile = 0; tile < kHeadTiles; ++tile) {
            attended[tile] *= rescale;
        }
        for (uint key_tile_index = 0; key_tile_index < kKeyTiles; ++key_tile_index) {
            threadgroup const float* values =
                value_lane + key_tile_index * kMatrixSide * kTileStride;
            for (uint tile = 0; tile < kHeadTiles; ++tile) {
                const Fragment value_pair(values[tile * kMatrixSide],
                                          values[tile * kMatrixSide + 1]);
                attended[tile] =
                    multiply_accumulate(scores[key_tile_index], value_pair, attended[tile]);
            }
        }
    }

    const uint row = first_row + group_row + row_in_tile;
    if (row >= rows) {
        return;
    }
    const float normalizer = 1 / total;
    device stored* output_row = output + row * row_stride + query_head * width + column_in_tile;
    for (uint tile = 0; tile < kHeadTiles; ++tile) {
        output_row[tile * kMatrixSide] = stored(attended[tile][0] * normalizer);
        output_row[tile * kMatrixSide + 1] = stored(attended[tile][1] * normalizer);
    }
}

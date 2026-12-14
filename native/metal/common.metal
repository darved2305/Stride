#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;

#pragma METAL fp contract(off)

constant uint kScoredRows [[function_constant(0)]];
constant uint kMatrixSide = 8;
constant uint kMatrixElements = kMatrixSide * kMatrixSide;

struct ProjectionShape {
    uint inputs;
    uint outputs;
};

struct AttentionShape {
    uint query_heads;
    uint kv_heads;
    uint head_width;
    uint cached_tokens;
    uint capacity_tokens;
};

#include "stride/metal.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

#include "shaders.hpp"
#include "stride/arena.hpp"
#include "stride/cpu.hpp"

namespace stride::metal {

namespace {

constexpr std::size_t kMemoryAlignment = 16;
constexpr std::size_t kMatrixSide = 8;
constexpr std::size_t kMatrixLanes = 32;
constexpr std::size_t kTilePaddingVectors = 1;
constexpr std::size_t kAcceleratedTileSide = 16;
constexpr std::size_t kAcceleratedKeyStep = 2 * kAcceleratedTileSide;
constexpr double kExactProductTolerance = 1e-6;
constexpr double kRelaxedProductTolerance = 1e-3;
constexpr double kGatedTolerance = 2e-3;
constexpr std::size_t kGateSide = 32;
constexpr std::size_t kGateGroups = 4;
constexpr std::size_t kGateWeightBytes = 2 * kGateSide * (kGateSide + 8) * 2;
constexpr std::size_t kMaxRowsPerKernel = 8;
constexpr float kLargestInt8 = 127;
constexpr NSUInteger kPageTableIndex = 6;
constexpr int kScrubbedByte = 0xFF;
constexpr std::uint32_t kEveryLayerFinite = std::numeric_limits<std::uint32_t>::max();

struct ProjectionShape {
    std::uint32_t inputs;
    std::uint32_t outputs;
};

struct GatedShape {
    std::uint32_t rows;
    std::uint32_t inputs;
    std::uint32_t outputs;
};

struct AttentionShape {
    std::uint32_t query_heads;
    std::uint32_t kv_heads;
    std::uint32_t head_width;
    std::uint32_t cached_tokens;
    std::uint32_t capacity_tokens;
};

enum Slot : std::size_t {
    kHidden,
    kNormalized,
    kQ,
    kK,
    kV,
    kAttended,
    kAttentionOutput,
    kMlpInput,
    kGateUp,
    kActivated,
    kMlpOutput,
    kQueryHeads,
    kScores,
    kWeights,
    kTotals,
    kAttendedHeads,
    kExpandedWeight,
    kPartials,
    kSlotCount,
};

enum Step : std::size_t {
    kInputNorm,
    kProjectQkv,
    kAppend,
    kAttend,
    kProjectAttention,
    kAddAttention,
    kPostAttentionNorm,
    kProjectGateUp,
    kActivate,
    kProjectDown,
    kAddMlp,
    kFinal,
};

std::uint32_t narrow(std::size_t value) {
    if (value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::length_error("value does not fit in a shader parameter");
    }
    return static_cast<std::uint32_t>(value);
}

bool matrix_layout_matches(id<MTLCommandQueue> queue, id<MTLComputePipelineState> probe) {
    if (probe.threadExecutionWidth != kMatrixLanes) {
        return false;
    }
    const id<MTLBuffer> elements =
        [queue.device newBufferWithLength:2 * kMatrixLanes * sizeof(float)
                                  options:MTLResourceStorageModeShared];
    const id<MTLCommandBuffer> commands = [queue commandBuffer];
    const id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:probe];
    [encoder setBuffer:elements offset:0 atIndex:0];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(kMatrixLanes, 1, 1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
        return false;
    }
    const auto* held = static_cast<const float*>(elements.contents);
    for (std::size_t lane = 0; lane < kMatrixLanes; ++lane) {
        const std::size_t row = (lane / 4 & 4) + lane / 2 % 4;
        const std::size_t column = (lane / 4 & 2) * 2 + lane % 2 * 2;
        for (std::size_t element = 0; element < 2; ++element) {
            if (held[lane * 2 + element] != static_cast<float>(row * kMatrixSide + column + element)) {
                return false;
            }
        }
    }
    return true;
}

bool has_matrix_accelerators(id<MTLDevice> device) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        return [device supportsFamily:MTLGPUFamilyApple10];
    }
#endif
    return false;
}

bool accelerated_multiply_matches(id<MTLCommandQueue> queue, id<MTLComputePipelineState> check,
                                  double value_tolerance) {
    constexpr std::size_t side = kAcceleratedTileSide;
    constexpr std::size_t step = kAcceleratedKeyStep;
    const auto value = [](std::size_t index, std::size_t salt) {
        return static_cast<float>(static_cast<double>((index * salt) % 13) - 6.0 +
                                  std::ldexp(static_cast<double>((index + salt) % 5), -13));
    };
    std::vector<float> left(side * side);
    std::vector<float> right(step * side);
    std::vector<float> values(step * step);
    for (std::size_t index = 0; index < left.size(); ++index) {
        left[index] = value(index, 7);
    }
    for (std::size_t index = 0; index < right.size(); ++index) {
        right[index] = value(index, 11);
    }
    for (std::size_t index = 0; index < values.size(); ++index) {
        values[index] = value(index, 5);
    }
    const id<MTLDevice> device = queue.device;
    const auto upload = [&](const std::vector<float>& data) {
        return [device newBufferWithBytes:data.data()
                                   length:data.size() * sizeof(float)
                                  options:MTLResourceStorageModeShared];
    };
    const id<MTLBuffer> results = [device newBufferWithLength:(step + 2) * side * sizeof(float)
                                                      options:MTLResourceStorageModeShared];
    const id<MTLCommandBuffer> commands = [queue commandBuffer];
    const id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:check];
    [encoder setBuffer:upload(left) offset:0 atIndex:0];
    [encoder setBuffer:upload(right) offset:0 atIndex:1];
    [encoder setBuffer:upload(values) offset:0 atIndex:2];
    [encoder setBuffer:results offset:0 atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(check.threadExecutionWidth, 1, 1)];
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
        return false;
    }
    const auto* actual = static_cast<const float*>(results.contents);
    for (std::size_t row = 0; row < side; ++row) {
        std::vector<double> scores(step);
        double largest = -std::numeric_limits<double>::infinity();
        for (std::size_t key = 0; key < step; ++key) {
            for (std::size_t inner = 0; inner < side; ++inner) {
                scores[key] += static_cast<double>(left[row * side + inner]) * right[key * side + inner];
            }
            largest = std::max(largest, scores[key]);
        }
        double total = 0;
        double total_magnitude = 0;
        for (const double score : scores) {
            total += score;
            total_magnitude += std::fabs(score);
        }
        if (!(std::fabs(actual[side * step + row] - largest) <=
              kExactProductTolerance * (std::fabs(largest) + 1)) ||
            !(std::fabs(actual[side * (step + 1) + row] - total) <=
              kExactProductTolerance * (total_magnitude + 1))) {
            return false;
        }
        for (std::size_t column = 0; column < step; ++column) {
            double expected = 0;
            double magnitude = 0;
            for (std::size_t key = 0; key < step; ++key) {
                expected += scores[key] * values[key * step + column];
                magnitude += std::fabs(scores[key] * values[key * step + column]);
            }
            if (!(std::fabs(actual[row * step + column] - expected) <=
                  value_tolerance * (magnitude + 1))) {
                return false;
            }
        }
    }
    return true;
}

std::string describe(NSError* error) {
    return error == nil ? "unknown error" : error.localizedDescription.UTF8String;
}

struct Tensor {
    id<MTLBuffer> buffer;
    std::size_t offset_bytes;
    std::size_t rows;
    std::size_t columns;
    id<MTLBuffer> scales = nil;
};

struct LayerBuffers {
    Tensor input_norm;
    Tensor q_weight;
    Tensor q_bias;
    Tensor k_weight;
    Tensor k_bias;
    Tensor v_weight;
    Tensor v_bias;
    Tensor o_weight;
    Tensor post_attention_norm;
    Tensor gate_up_weight;
    Tensor down_weight;
};

}

struct KeyValueCache::Storage {
    id<MTLBuffer> buffer;
    std::size_t layer_key_bytes;
    std::size_t layer_value_bytes;
    std::size_t rows;
    std::size_t tokens_per_page = 0;
};

namespace {

struct DirectRows {
    std::size_t projection;
    std::size_t attention;
    std::size_t gate;
};

struct CacheKernels {
    id<MTLComputePipelineState> append_keys_and_values;
    id<MTLComputePipelineState> attend_rows;
    id<MTLComputePipelineState> attend_prompt;
    id<MTLComputePipelineState> attend_prompt_accelerated = nil;
};

}

struct Model::State {
    State(const ModelShape& model_shape, const ModelWeights& weights, Precision storage,
          const Tuning& limits);

    double working_set_budget() const;
    id<MTLBuffer> allocate(std::size_t bytes) const;
    void grow(id<MTLBuffer> __strong& buffer, std::size_t bytes) const;
    Tensor upload(std::initializer_list<WeightTensor> stacked) const;
    Tensor upload_matrix(std::initializer_list<WeightTensor> stacked) const;
    id<MTLComputePipelineState> pipeline(NSString* name, std::uint32_t scored_rows = 1) const;
    id<MTLComputePipelineState> build(id<MTLLibrary> source, NSString* name,
                                      std::uint32_t scored_rows, std::uint32_t page_tokens) const;
    CacheKernels build_cache_kernels(std::size_t tokens_per_page) const;
    std::size_t prompt_attention_threads(const CacheKernels& kernels) const;
    void prepare_accelerated_attention(MTLCompileOptions* options);
    void prepare_gated_projection();
    void prepare_rotary();
    bool fuses_gate(std::size_t rows) const;
    void prepare(std::size_t rows, std::size_t visible_tokens, std::size_t partial_elements = 0);
    std::size_t decode_splits(std::size_t visible_tokens) const;
    void prepare_inputs(std::size_t rows, std::size_t pages);
    Tensor slot(std::size_t index, std::size_t rows, std::size_t columns) const;


    ModelShape shape;
    Tuning tuning;
    Precision precision;
    std::size_t stored_element_bytes;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLLibrary> accelerated_library = nil;
    id<MTLComputePipelineState> embed;
    id<MTLComputePipelineState> add_bias;
    id<MTLComputePipelineState> silu_product;
    id<MTLComputePipelineState> silu_product_stored;
    id<MTLComputePipelineState> add_residual;
    id<MTLComputePipelineState> rms_norm;
    std::array<id<MTLComputePipelineState>, kMaxRowsPerKernel> project_rows;
    id<MTLComputePipelineState> embed_int8;
    id<MTLComputePipelineState> expand_int8;
    std::array<id<MTLComputePipelineState>, kMaxRowsPerKernel> project_rows_int8;
    id<MTLComputePipelineState> rotate;
    id<MTLComputePipelineState> merge_rows;
    CacheKernels contiguous_kernels;
    std::map<std::size_t, CacheKernels> paged_kernels;
    std::size_t prompt_attention_bytes = 0;
    bool fused_prompt_attention = false;
    bool accelerated_prompt_attention = false;
    id<MTLComputePipelineState> project_gated = nil;
    id<MTLComputePipelineState> rotary_prompt = nil;
    id<MTLComputePipelineState> rotary_decode = nil;
    id<MTLComputePipelineState> split_queries;
    id<MTLComputePipelineState> causal_weights;
    id<MTLComputePipelineState> join_heads;
    Tensor embedding;
    std::vector<LayerBuffers> layers;
    Tensor final_norm;
    DirectRows direct{};
    ArenaPlan plan;
    id<MTLBuffer> scratch;
    id<MTLBuffer> inputs;
    id<MTLBuffer> outputs;
    std::map<std::array<std::size_t, 4>, MPSMatrixMultiplication*> multiplications;
    std::mutex in_use;
    StepTiming last_step;
    bool profiling = false;
};

namespace {

class Submission {
public:
    explicit Submission(id<MTLCommandQueue> queue) : queue_(queue) {}

    ~Submission() {
        finish_encoding();
        for (const id<MTLCommandBuffer>& submitted : in_flight_) {
            [submitted waitUntilCompleted];
        }
    }

    id<MTLComputeCommandEncoder> compute(id<MTLComputePipelineState> pipeline) {
        if (encoder_ == nil) {
            encoder_ = [commands() computeCommandEncoder];
        }
        [encoder_ setComputePipelineState:pipeline];
        return encoder_;
    }

    id<MTLCommandBuffer> matrix_commands() {
        finish_encoding();
        return commands();
    }

    void commit() {
        finish_encoding();
        if (commands_ == nil) {
            return;
        }
        [commands_ commit];
        in_flight_.push_back(commands_);
        commands_ = nil;
    }

    void wait() {
        commit();
        NSError* error = nil;
        bool failed = false;
        for (const id<MTLCommandBuffer>& submitted : in_flight_) {
            [submitted waitUntilCompleted];
            if (submitted.status != MTLCommandBufferStatusCompleted && !failed) {
                failed = true;
                error = submitted.error;
            }
            record_gpu_time(submitted);
        }
        in_flight_.clear();
        if (failed) {
            throw std::runtime_error("GPU command failed: " + describe(error));
        }
    }

    double gpu_seconds() const { return gpu_seconds_; }
    double gpu_span_seconds() const { return submissions_ == 0 ? 0 : last_end_ - first_start_; }
    std::size_t submissions() const { return submissions_; }

private:
    void record_gpu_time(id<MTLCommandBuffer> submitted) {
        const CFTimeInterval start = submitted.GPUStartTime;
        const CFTimeInterval end = submitted.GPUEndTime;
        if (end <= start) {
            return;
        }
        first_start_ = submissions_ == 0 ? start : std::min(first_start_, start);
        last_end_ = submissions_ == 0 ? end : std::max(last_end_, end);
        gpu_seconds_ += end - start;
        ++submissions_;
    }

    id<MTLCommandBuffer> commands() {
        if (commands_ == nil) {
            commands_ = [queue_ commandBuffer];
        }
        return commands_;
    }

    void finish_encoding() {
        [encoder_ endEncoding];
        encoder_ = nil;
    }

    id<MTLCommandQueue> queue_;
    std::vector<id<MTLCommandBuffer>> in_flight_;
    id<MTLCommandBuffer> commands_ = nil;
    id<MTLComputeCommandEncoder> encoder_ = nil;
    double gpu_seconds_ = 0;
    double first_start_ = 0;
    double last_end_ = 0;
    std::size_t submissions_ = 0;
};

void bind(id<MTLComputeCommandEncoder> encoder, std::initializer_list<Tensor> tensors) {
    NSUInteger index = 0;
    for (const Tensor& tensor : tensors) {
        [encoder setBuffer:tensor.buffer offset:tensor.offset_bytes atIndex:index++];
    }
}

template <typename T>
void bind_value(id<MTLComputeCommandEncoder> encoder, const T& value, NSUInteger index) {
    [encoder setBytes:&value length:sizeof(T) atIndex:index];
}

void dispatch_elements(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
                       std::size_t columns, std::size_t rows) {
    const std::size_t width = std::min<std::size_t>(pipeline.maxTotalThreadsPerThreadgroup, columns);
    [encoder dispatchThreads:MTLSizeMake(columns, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
}

std::size_t group_threads(id<MTLComputePipelineState> pipeline, std::size_t wanted_threads,
                          std::size_t memory_bytes_per_simdgroup) {
    const std::size_t width = pipeline.threadExecutionWidth;
    const std::size_t most_threads =
        std::min<std::size_t>(wanted_threads, pipeline.maxTotalThreadsPerThreadgroup);
    const std::size_t most_groups =
        pipeline.device.maxThreadgroupMemoryLength / memory_bytes_per_simdgroup;
    return std::clamp<std::size_t>(most_threads / width, 1, std::max<std::size_t>(most_groups, 1)) *
           width;
}

std::size_t submission_rows(const Tuning& tuning, bool fused_attention,
                            std::size_t visible_tokens) {
    if (fused_attention) {
        return tuning.prompt_rows_per_submission;
    }
    return std::clamp<std::size_t>(
        tuning.attention_score_bytes / (visible_tokens * sizeof(float)), 1,
        tuning.prompt_rows_per_submission);
}

std::size_t heads_per_tile(const ModelShape& shape, const Tuning& tuning, std::size_t rows,
                           std::size_t visible_tokens) {
    const std::size_t head_bytes = rows * visible_tokens * sizeof(float);
    return std::clamp<std::size_t>(tuning.attention_score_bytes / head_bytes, 1,
                                   shape.query_heads / shape.kv_heads);
}

DirectRows direct_rows(const Tuning& tuning, Precision precision, bool same_as_single_steps) {
    if (same_as_single_steps) {
        return {tuning.direct_rows, tuning.direct_rows, tuning.direct_rows};
    }
    return {precision == Precision::int8 ? tuning.direct_projection_rows_int8
                                         : tuning.direct_projection_rows,
            tuning.direct_attention_rows, tuning.direct_gate_rows};
}

ArenaPlan plan_scratch(const ModelShape& shape, const Tuning& tuning, Precision precision,
                       bool fused_attention, bool fused_gate, const DirectRows& direct,
                       std::size_t rows, std::size_t visible_tokens,
                       std::size_t partial_elements) {
    const std::size_t channels = checked_product(rows, shape.channels);
    const std::size_t kv_channels = checked_product(rows, shape.kv_channels());
    const std::size_t intermediate =
        (checked_product(rows, shape.intermediate_channels) + 3) / 4 * 4;
    const bool materialized_scores = rows > 1 && !fused_attention;
    const std::size_t batched_channels = materialized_scores ? channels : 0;
    const std::size_t scores =
        !materialized_scores ? 0
                  : checked_product(heads_per_tile(shape, tuning, rows, visible_tokens) * rows,
                                    visible_tokens);
    std::vector<Lifetime> lifetimes(kSlotCount);
    lifetimes[kHidden] = {channels, kInputNorm, kFinal};
    lifetimes[kNormalized] = {channels, kInputNorm, kProjectQkv};
    const std::size_t block_rows = tuning.prompt_attention_rows;
    const std::size_t query_rows =
        fused_attention && rows > 1 ? (rows + block_rows - 1) / block_rows * block_rows : rows;
    lifetimes[kQ] = {checked_product(query_rows, shape.channels), kProjectQkv, kAttend};
    lifetimes[kK] = {kv_channels, kProjectQkv, kAppend};
    lifetimes[kV] = {kv_channels, kProjectQkv, kAppend};
    lifetimes[kAttended] = {channels, kAttend, kProjectAttention};
    lifetimes[kAttentionOutput] = {channels, kProjectAttention, kAddAttention};
    lifetimes[kMlpInput] = {channels, kPostAttentionNorm, kActivate};
    lifetimes[kGateUp] = {fused_gate ? 0 : 2 * intermediate, kProjectGateUp, kActivate};
    lifetimes[kActivated] = {intermediate, kActivate, kProjectDown};
    lifetimes[kMlpOutput] = {channels, kProjectDown, kAddMlp};
    lifetimes[kQueryHeads] = {batched_channels, kAttend, kAttend};
    lifetimes[kScores] = {scores, kAttend, kAttend};
    lifetimes[kWeights] = {scores, kAttend, kAttend};
    lifetimes[kTotals] = {!materialized_scores ? 0 : checked_product(rows, shape.query_heads), kAttend,
                          kAttend};
    lifetimes[kAttendedHeads] = {batched_channels, kAttend, kAttend};
    lifetimes[kPartials] = {partial_elements, kAttend, kAttend};
    if (precision == Precision::int8 && rows > direct.projection) {
        const std::size_t largest_matrix =
            checked_product(shape.channels,
                            std::max(shape.channels,
                                     (fused_gate ? 1 : 2) * shape.intermediate_channels));
        lifetimes[kExpandedWeight] = {(largest_matrix + 1) / 2, kInputNorm, kFinal};
    }
    return plan_arena(lifetimes);
}

}

Model::State::State(const ModelShape& model_shape, const ModelWeights& weights, Precision storage,
                    const Tuning& limits)
    : shape(model_shape),
      tuning(limits),
      precision(storage),
      stored_element_bytes(storage == Precision::float32 ? 4 : 2) {
    shape.validate();
    weights.validate(shape);
    if (shape.head_width() % 4 != 0) {
        throw std::invalid_argument("Metal attention needs a head width divisible by 4");
    }
    if (tuning.prompt_rows_per_submission == 0 || tuning.attention_score_bytes == 0 ||
        tuning.decode_threads_per_head == 0 || tuning.decode_split_keys == 0 ||
        tuning.decode_splits == 0 || tuning.quantized_group == 0 ||
        tuning.quantized_group % 4 != 0 || tuning.direct_rows == 0 ||
        tuning.direct_projection_rows == 0 || tuning.direct_projection_rows_int8 == 0 ||
        tuning.direct_attention_rows == 0 || tuning.direct_gate_rows == 0 ||
        tuning.prompt_attention_rows == 0 || tuning.prompt_attention_rows % kMatrixSide != 0 ||
        tuning.prompt_attention_keys == 0 || tuning.prompt_attention_keys % kMatrixSide != 0 || !(tuning.working_set_fraction > 0) ||
        (tuning.rotary_pairs != 16 && tuning.rotary_pairs != 32) ||
        tuning.rotary_groups == 0 || tuning.rotary_groups > kMatrixLanes ||
        tuning.working_set_fraction > 1) {
        throw std::invalid_argument("GPU tuning values are out of range");
    }
    device = MTLCreateSystemDefaultDevice();
    if (device == nil || !MPSSupportsMTLDevice(device)) {
        throw std::runtime_error("no supported Metal device is available");
    }
    queue = [device newCommandQueue];
    MTLCompileOptions* options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;
    options.preprocessorMacros = @{
        @"ROTARY_INT8" : @(storage == Precision::int8 ? 1 : 0),
        @"ROTARY_PAIRS" : @(tuning.rotary_pairs),
        @"stored" : storage == Precision::float32 ? @"float" : @"half",
        @"QUANTIZED_GROUP" : @(tuning.quantized_group),
        @"MAX_DIRECT_ROWS" : @(kMaxRowsPerKernel),
        @"HEAD_VECTORS" : @(shape.head_width() / 4),
        @"HEAD_LANES" : @(std::min<std::size_t>(std::bit_ceil(shape.head_width() / 4),
                                                kMatrixLanes)),
        @"PROMPT_QUERY_BLOCK" : @(tuning.prompt_attention_rows),
        @"PROMPT_KEY_BLOCK" : @(tuning.prompt_attention_keys),
        @"TILE_PADDING_VECTORS" : @(kTilePaddingVectors)
    };
    NSError* error = nil;
    library = [device newLibraryWithSource:@(kShaderSource) options:options error:&error];
    if (library == nil) {
        throw std::runtime_error("shader compilation failed: " + describe(error));
    }
    embed = pipeline(@"embed");
    add_bias = pipeline(@"add_bias");
    silu_product = pipeline(@"silu_product");
    silu_product_stored = pipeline(@"silu_product_stored");
    add_residual = pipeline(@"add_residual");
    rms_norm = pipeline(@"rms_norm");
    embed_int8 = pipeline(@"embed_int8");
    expand_int8 = pipeline(@"expand_int8");
    for (std::size_t index = 0; index < kMaxRowsPerKernel; ++index) {
        project_rows[index] = pipeline(@"project_rows", narrow(index + 1));
        project_rows_int8[index] = pipeline(@"project_rows_int8", narrow(index + 1));
    }
    rotate = pipeline(@"rotate");
    merge_rows = pipeline(@"merge_rows");
    prepare_accelerated_attention(options);
    prepare_gated_projection();
    prepare_rotary();
    contiguous_kernels = build_cache_kernels(0);
    const std::size_t width = shape.head_width();
    prompt_attention_bytes =
        2 * tuning.prompt_attention_keys * (width + 4 * kTilePaddingVectors) * sizeof(float);
    fused_prompt_attention = width % kMatrixSide == 0 &&
                             contiguous_kernels.attend_prompt.threadExecutionWidth == kMatrixLanes &&
                             prompt_attention_bytes <= device.maxThreadgroupMemoryLength &&
                             prompt_attention_threads(contiguous_kernels) <=
                                 contiguous_kernels.attend_prompt.maxTotalThreadsPerThreadgroup &&
                             matrix_layout_matches(queue, pipeline(@"probe_matrix_layout"));
    fused_prompt_attention = fused_prompt_attention || accelerated_prompt_attention;
    split_queries = pipeline(@"split_queries");
    causal_weights = pipeline(@"causal_weights");
    join_heads = pipeline(@"join_heads");

    const std::size_t weight_bytes = checked_product(
        storage == Precision::int8 ? 1 : stored_element_bytes,
        shape.vocabulary_rows * shape.channels +
            shape.layers * (2 * shape.channels * (shape.channels + shape.kv_channels()) +
                            3 * shape.channels * shape.intermediate_channels));
    if (static_cast<double>(weight_bytes) > working_set_budget()) {
        throw std::runtime_error("model weights exceed the safe GPU memory budget");
    }
    embedding = upload_matrix({weights.embedding});
    final_norm = upload({weights.final_norm});
    for (const LayerWeights& layer : weights.layers) {
        layers.push_back({upload({layer.input_norm}), upload_matrix({layer.q_weight}),
                          upload({layer.q_bias}), upload_matrix({layer.k_weight}),
                          upload({layer.k_bias}), upload_matrix({layer.v_weight}),
                          upload({layer.v_bias}), upload_matrix({layer.o_weight}),
                          upload({layer.post_attention_norm}),
                          upload_matrix({layer.gate_weight, layer.up_weight}),
                          upload_matrix({layer.down_weight})});
    }
}

double Model::State::working_set_budget() const {
    return static_cast<double>(device.recommendedMaxWorkingSetSize) * tuning.working_set_fraction;
}

id<MTLBuffer> Model::State::allocate(std::size_t bytes) const {
    if (static_cast<double>(device.currentAllocatedSize) + static_cast<double>(bytes) >
        working_set_budget()) {
        throw std::bad_alloc();
    }
    const id<MTLBuffer> buffer = [device newBufferWithLength:bytes
                                                     options:MTLResourceStorageModeShared];
    if (buffer == nil) {
        throw std::bad_alloc();
    }
    return buffer;
}

namespace {

class StackedWeights {
public:
    StackedWeights(std::initializer_list<WeightTensor> parts)
        : parts_(parts), columns_(parts.begin()->columns()) {
        for (const WeightTensor& part : parts_) {
            if (part.columns() != columns_) {
                throw std::invalid_argument("stacked weights need the same number of columns");
            }
            rows_ += part.rows();
        }
    }

    std::size_t rows() const { return rows_; }
    std::size_t columns() const { return columns_; }

    template <typename Use>
    void for_each_row(Use use) const {
        std::vector<float> values(columns_);
        std::size_t first = 0;
        for (const WeightTensor& part : parts_) {
            for (std::size_t row = 0; row < part.rows(); ++row) {
                part.copy_row(row, values);
                use(first + row, std::span<const float>(values));
            }
            first += part.rows();
        }
    }

private:
    std::initializer_list<WeightTensor> parts_;
    std::size_t rows_ = 0;
    std::size_t columns_;
};

}

Tensor Model::State::upload(std::initializer_list<WeightTensor> parts) const {
    const StackedWeights stacked(parts);
    const std::size_t rows = stacked.rows();
    const std::size_t columns = stacked.columns();
    const std::size_t elements = checked_product(rows, columns);
    const Tensor tensor{allocate(checked_product(elements, stored_element_bytes)), 0, rows, columns};
    void* contents = tensor.buffer.contents;
    stacked.for_each_row([&](std::size_t row, std::span<const float> values) {
        if (stored_element_bytes == sizeof(float)) {
            std::ranges::copy(values, static_cast<float*>(contents) + row * columns);
            return;
        }
        auto* destination = static_cast<_Float16*>(contents) + row * columns;
        bool finite = true;
        for (std::size_t column = 0; column < columns; ++column) {
            destination[column] = static_cast<_Float16>(values[column]);
            finite &= std::isfinite(static_cast<float>(destination[column]));
        }
        if (!finite) {
            throw std::invalid_argument("a weight is too large for 16-bit storage");
        }
    });
    return tensor;
}

Tensor Model::State::upload_matrix(std::initializer_list<WeightTensor> parts) const {
    if (precision != Precision::int8) {
        return upload(parts);
    }
    const StackedWeights stacked(parts);
    const std::size_t rows = stacked.rows();
    const std::size_t columns = stacked.columns();
    const std::size_t group = tuning.quantized_group;
    const std::size_t groups = (columns + group - 1) / group;
    const Tensor tensor{allocate(checked_product(rows, columns)), 0, rows, columns,
                        allocate(checked_product(rows * groups, sizeof(_Float16)))};
    auto* codes = static_cast<std::int8_t*>(tensor.buffer.contents);
    auto* scales = static_cast<_Float16*>(tensor.scales.contents);
    stacked.for_each_row([&](std::size_t row, std::span<const float> values) {
        for (std::size_t index = 0; index < groups; ++index) {
            const std::size_t start = index * group;
            const std::size_t end = std::min(start + group, columns);
            float largest = 0;
            for (std::size_t column = start; column < end; ++column) {
                if (!std::isfinite(values[column])) {
                    throw std::invalid_argument("a weight is not finite");
                }
                largest = std::max(largest, std::fabs(values[column]));
            }
            auto scale = static_cast<_Float16>(largest / kLargestInt8);
            if (!std::isfinite(static_cast<float>(scale))) {
                throw std::invalid_argument("a weight is too large for 8-bit storage");
            }
            if (static_cast<float>(scale) == 0) {
                scale = 1;
            }
            scales[row * groups + index] = scale;
            for (std::size_t column = start; column < end; ++column) {
                const float code = std::nearbyint(values[column] / static_cast<float>(scale));
                codes[row * columns + column] =
                    static_cast<std::int8_t>(std::clamp(code, -kLargestInt8, kLargestInt8));
            }
        }
    });
    return tensor;
}

void Model::State::prepare_accelerated_attention(MTLCompileOptions* options) {
    const std::size_t width = shape.head_width();
    if (!tuning.matrix_accelerators || !has_matrix_accelerators(device) ||
        width % kAcceleratedKeyStep != 0) {
        return;
    }
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        MTLCompileOptions* accelerated_options = [options copy];
        accelerated_options.languageVersion = MTLLanguageVersion4_0;
        NSError* error = nil;
        NSString* source = @(kAcceleratedShaderSource);
        id<MTLLibrary> accelerated = nil;
        if (precision != Precision::float32 && (tuning.rotary_prompt || tuning.rotary_decode)) {
            accelerated = [device newLibraryWithSource:[source stringByAppendingString:@(kRotaryShaderSource)]
                                                options:accelerated_options
                                                  error:&error];
        }
        if (accelerated == nil) {
            accelerated = [device newLibraryWithSource:source options:accelerated_options error:&error];
        }
        if (accelerated == nil) {
            return;
        }
        id<MTLComputePipelineState> kernel = nil;
        id<MTLComputePipelineState> check = nil;
        try {
            kernel = build(accelerated, @"attend_prompt_accelerated", 1, 0);
            check = build(accelerated, @"check_accelerated_multiply", 1, 0);
        } catch (const std::runtime_error&) {
            return;
        }
        const double value_tolerance = precision == Precision::float32 ? kExactProductTolerance
                                                                       : kRelaxedProductTolerance;
        if (kernel.threadExecutionWidth != kMatrixLanes ||
            check.threadExecutionWidth != kMatrixLanes ||
            !accelerated_multiply_matches(queue, check, value_tolerance)) {
            return;
        }
        accelerated_library = accelerated;
        accelerated_prompt_attention = true;
    }
#endif
}

void encode_gated_projection(id<MTLComputeCommandEncoder> encoder,
                             const Tensor& x, const Tensor& gate_up, const Tensor& activated) {
    const bool quantized = gate_up.scales != nil;
    const std::size_t outputs = gate_up.rows / 2;
    const std::size_t groups = quantized ? kGateGroups : 1;
    const std::size_t block_rows = groups * kGateSide;
    bind(encoder, {x, gate_up, activated});
    bind_value(encoder, GatedShape{narrow(x.rows), narrow(x.columns), narrow(outputs)}, 3);
    if (quantized) {
        [encoder setBuffer:gate_up.scales offset:0 atIndex:4];
        [encoder setThreadgroupMemoryLength:kGateWeightBytes atIndex:0];
    }
    [encoder dispatchThreadgroups:MTLSizeMake((outputs + kGateSide - 1) / kGateSide,
                                              (x.rows + block_rows - 1) / block_rows, 1)
            threadsPerThreadgroup:MTLSizeMake(groups * kMatrixLanes, 1, 1)];
}

bool gated_projection_matches(id<MTLCommandQueue> queue, id<MTLComputePipelineState> kernel,
                              bool quantized, std::size_t quantized_group) {
    constexpr std::size_t rows = kGateGroups * kGateSide + 1;
    constexpr std::size_t outputs = kGateSide + 5;
    const std::size_t inputs = 2 * kGateSide;
    const std::size_t scale_columns = (inputs + quantized_group - 1) / quantized_group;
    const id<MTLDevice> device = queue.device;
    const auto allocate = [&](std::size_t bytes) {
        return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    };
    const Tensor x{allocate(rows * inputs * sizeof(_Float16)), 0, rows, inputs};
    const Tensor gate_up{allocate(2 * outputs * inputs * sizeof(_Float16)), 0, 2 * outputs, inputs,
                         quantized ? allocate(2 * outputs * scale_columns * sizeof(_Float16)) : nil};
    const Tensor activated{allocate(rows * outputs * sizeof(_Float16)), 0, rows, outputs};
    auto* x_values = static_cast<_Float16*>(x.buffer.contents);
    std::vector<double> weights(2 * outputs * inputs);
    for (std::size_t index = 0; index < rows * inputs; ++index) {
        x_values[index] = static_cast<_Float16>(static_cast<int>(index * 7 % 31) - 15) / 16;
    }
    for (std::size_t index = 0; index < weights.size(); ++index) {
        const int code = static_cast<int>(index * 11 % 61) - 30;
        if (quantized) {
            const std::size_t scale = index / inputs * scale_columns + index % inputs / quantized_group;
            auto& stored_scale = static_cast<_Float16*>(gate_up.scales.contents)[scale];
            stored_scale = static_cast<_Float16>(1 + scale % 3) / 256;
            static_cast<std::int8_t*>(gate_up.buffer.contents)[index] = static_cast<std::int8_t>(code);
            weights[index] = static_cast<double>(code) * static_cast<double>(stored_scale);
        } else {
            weights[index] = static_cast<double>(code) / 256;
            static_cast<_Float16*>(gate_up.buffer.contents)[index] = static_cast<_Float16>(weights[index]);
        }
    }
    const id<MTLCommandBuffer> commands = [queue commandBuffer];
    const id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:kernel];
    encode_gated_projection(encoder, x, gate_up, activated);
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
        return false;
    }
    const auto* actual = static_cast<const _Float16*>(activated.buffer.contents);
    for (std::size_t row = 0; row < rows; ++row) {
        const auto product = [&](std::size_t output) {
            double total = 0;
            for (std::size_t input = 0; input < inputs; ++input) {
                total += static_cast<double>(x_values[row * inputs + input]) *
                         weights[output * inputs + input];
            }
            return total;
        };
        for (std::size_t output = 0; output < outputs; ++output) {
            const double gate = product(output);
            const double expected = gate / (1 + std::exp(-gate)) * product(outputs + output);
            if (!(std::fabs(static_cast<double>(actual[row * outputs + output]) - expected) <=
                  kGatedTolerance * (std::fabs(expected) + 1))) {
                return false;
            }
        }
    }
    return true;
}

void Model::State::prepare_gated_projection() {
    const bool quantized = precision == Precision::int8;
    if (accelerated_library == nil || precision == Precision::float32 ||
        shape.channels % kGateSide != 0 ||
        (quantized && tuning.quantized_group % kGateSide != 0) ||
        device.maxThreadgroupMemoryLength < kGateWeightBytes) {
        return;
    }
    id<MTLComputePipelineState> kernel = nil;
    try {
        kernel = build(accelerated_library, quantized ? @"project_gated_int8" : @"project_gated",
                       1, 0);
    } catch (const std::runtime_error&) {
        return;
    }
    if (kernel.threadExecutionWidth == kMatrixLanes &&
        kernel.maxTotalThreadsPerThreadgroup >= kGateGroups * kMatrixLanes &&
        gated_projection_matches(queue, kernel, quantized, tuning.quantized_group)) {
        project_gated = kernel;
    }
}

void encode_rotary(id<MTLComputeCommandEncoder> encoder, const Tensor& x, const Tensor& weight,
                   const Tensor& bias, const Tensor& cosines, const Tensor& sines,
                   const Tensor& output, std::size_t pairs, std::size_t threads) {
    const Tensor scales{weight.scales != nil ? weight.scales : weight.buffer, 0, 1, 1};
    bind(encoder, {x, weight, scales, bias, cosines, sines, output});
    bind_value(encoder, GatedShape{narrow(x.rows), narrow(x.columns), narrow(weight.rows)}, 7);
    [encoder dispatchThreadgroups:MTLSizeMake((weight.rows / 2 + pairs - 1) / pairs,
                                              (x.rows + kGateSide - 1) / kGateSide, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

bool rotary_matches(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pipeline,
                    std::size_t width, std::size_t group_size, std::size_t rows,
                    std::size_t pairs, std::size_t threads) {
    const bool quantized = group_size != 0;
    const std::size_t inputs = quantized ? 2 * group_size : 2 * kGateSide;
    const std::size_t outputs = 2 * width;
    const auto tensor = [&](std::size_t height, std::size_t columns, std::size_t bytes) {
        const auto buffer = [queue.device newBufferWithLength:height * columns * bytes
                                                       options:MTLResourceStorageModeShared];
        if (buffer == nil) {
            throw std::runtime_error("cannot allocate rotary test buffer");
        }
        return Tensor{buffer, 0, height, columns};
    };
    const Tensor x = tensor(rows, inputs, sizeof(_Float16));
    Tensor weight = tensor(outputs, inputs, quantized ? 1 : sizeof(_Float16));
    const Tensor bias = tensor(1, outputs, sizeof(_Float16));
    const Tensor cosines = tensor(rows, width / 2, sizeof(float));
    const Tensor sines = tensor(rows, width / 2, sizeof(float));
    const Tensor output = tensor(rows, outputs, sizeof(float));
    if (quantized) {
        weight.scales = tensor(outputs, 2, sizeof(_Float16)).buffer;
    }
    auto* values = static_cast<_Float16*>(x.buffer.contents);
    auto* biases = static_cast<_Float16*>(bias.buffer.contents);
    auto* cosine = static_cast<float*>(cosines.buffer.contents);
    auto* sine = static_cast<float*>(sines.buffer.contents);
    for (std::size_t i = 0; i < rows * inputs; ++i) {
        values[i] = static_cast<_Float16>(static_cast<int>(i * 3 % 31) - 15) / 16;
    }
    for (std::size_t i = 0; i < rows * width / 2; ++i) {
        cosine[i] = std::cos(static_cast<float>(i));
        sine[i] = std::sin(static_cast<float>(i));
    }
    std::vector<double> weights(outputs * inputs);
    for (std::size_t i = 0; i < outputs; ++i) {
        biases[i] = static_cast<_Float16>(i % 23) / 32;
        for (std::size_t k = 0; k < inputs; ++k) {
            const std::size_t index = i * inputs + k;
            const int code = static_cast<int>(index * 7 % 19) - 9;
            if (quantized) {
                const std::size_t group = index / group_size;
                const auto scale = static_cast<_Float16>(group % 3 + 1) / 256;
                static_cast<_Float16*>(weight.scales.contents)[group] = scale;
                static_cast<std::int8_t*>(weight.buffer.contents)[index] = code;
                weights[index] = code * static_cast<double>(scale);
            } else {
                weights[index] = static_cast<double>(code) / 256;
                static_cast<_Float16*>(weight.buffer.contents)[index] = weights[index];
            }
        }
    }
    const auto commands = [queue commandBuffer];
    const auto encoder = [commands computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    encode_rotary(encoder, x, weight, bias, cosines, sines, output, pairs, threads);
    [encoder endEncoding];
    [commands commit];
    [commands waitUntilCompleted];
    if (commands.status != MTLCommandBufferStatusCompleted) {
        return false;
    }
    const auto* actual = static_cast<const float*>(output.buffer.contents);
    for (std::size_t row = 0; row < rows; ++row) {
        const auto product = [&](std::size_t channel) {
            double sum = biases[channel];
            for (std::size_t k = 0; k < inputs; ++k) {
                sum += static_cast<double>(values[row * inputs + k]) * weights[channel * inputs + k];
            }
            return sum;
        };
        for (std::size_t pair = 0; pair < outputs / 2; ++pair) {
            const std::size_t first = pair / (width / 2) * width + pair % (width / 2);
            const std::size_t angle = row * (width / 2) + pair % (width / 2);
            const double a = product(first);
            const double b = product(first + width / 2);
            const double low = a * cosine[angle] - b * sine[angle];
            const double high = a * sine[angle] + b * cosine[angle];
            const std::size_t index = row * outputs + first;
            if (!(std::abs(actual[index] - low) <= kExactProductTolerance &&
                  std::abs(actual[index + width / 2] - high) <= kExactProductTolerance)) {
                return false;
            }
        }
    }
    return true;
}

void Model::State::prepare_rotary() {
    const bool quantized = precision == Precision::int8;
    const auto width = shape.head_width();
    if (accelerated_library == nil || precision == Precision::float32 ||
        (quantized && (tuning.quantized_group % kGateSide != 0 ||
                       shape.channels % tuning.quantized_group != 0 ||
                       tuning.quantized_group > 4 * kGateSide)) ||
        shape.channels % kGateSide != 0 || width / 2 % tuning.rotary_pairs != 0 ||
        width > 4 * kGateSide) {
        return;
    }
    const auto checked = [&](NSString* name, std::size_t rows, std::size_t pairs,
                             std::size_t threads) -> id<MTLComputePipelineState> {
        try {
            const auto kernel = build(accelerated_library, name, 1, 0);
            if (kernel.threadExecutionWidth == kMatrixLanes &&
                kernel.maxTotalThreadsPerThreadgroup >= threads &&
                rotary_matches(queue, kernel, width, quantized ? tuning.quantized_group : 0,
                               rows, pairs, threads)) {
                return kernel;
            }
        } catch (const std::runtime_error&) {
            return nil;
        }
        return nil;
    };
    if (tuning.rotary_prompt) {
        rotary_prompt = checked(@"project_rotary", kGateSide + 1, tuning.rotary_pairs, kMatrixLanes);
    }
    if (tuning.rotary_decode) {
        rotary_decode = checked(@"decode_rotary", 1, tuning.rotary_groups,
                                tuning.rotary_groups * kMatrixLanes);
    }
}

bool Model::State::fuses_gate(std::size_t rows) const {
    return project_gated != nil && rows > direct.gate;
}

id<MTLComputePipelineState> Model::State::build(id<MTLLibrary> source, NSString* name,
                                                std::uint32_t scored_rows,
                                                std::uint32_t page_tokens) const {
    NSError* error = nil;
    MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:&scored_rows type:MTLDataTypeUInt atIndex:0];
    [constants setConstantValue:&page_tokens type:MTLDataTypeUInt atIndex:1];
    const id<MTLFunction> function = [source newFunctionWithName:name
                                                  constantValues:constants
                                                           error:&error];
    const id<MTLComputePipelineState> state =
        function == nil ? nil : [device newComputePipelineStateWithFunction:function error:&error];
    if (state == nil) {
        throw std::runtime_error(std::string("cannot build shader ") + name.UTF8String + ": " +
                                 describe(error));
    }
    return state;
}

id<MTLComputePipelineState> Model::State::pipeline(NSString* name,
                                                   std::uint32_t scored_rows) const {
    return build(library, name, scored_rows, 0);
}

CacheKernels Model::State::build_cache_kernels(std::size_t tokens_per_page) const {
    const std::uint32_t page_tokens = narrow(tokens_per_page);
    CacheKernels kernels{build(library, @"append_keys_and_values", 1, page_tokens),
                         build(library, @"attend_rows", 1, page_tokens),
                         build(library, @"attend_prompt", 1, page_tokens)};
    if (accelerated_prompt_attention) {
        kernels.attend_prompt_accelerated =
            build(accelerated_library, @"attend_prompt_accelerated", 1, page_tokens);
    }
    return kernels;
}

std::size_t Model::State::prompt_attention_threads(const CacheKernels& kernels) const {
    return shape.query_heads / shape.kv_heads * tuning.prompt_attention_rows / kMatrixSide *
           kernels.attend_prompt.threadExecutionWidth;
}

std::size_t Model::State::decode_splits(std::size_t visible_tokens) const {
    if (visible_tokens <= tuning.decode_split_keys) {
        return 1;
    }
    return std::min(tuning.decode_splits,
                    (visible_tokens + tuning.decode_split_keys - 1) / tuning.decode_split_keys);
}

void Model::State::prepare(std::size_t rows, std::size_t visible_tokens,
                           std::size_t partial_elements) {
    plan = plan_scratch(shape, tuning, precision, fused_prompt_attention, fuses_gate(rows), direct,
                        rows, visible_tokens, partial_elements);
    grow(scratch, checked_product(plan.capacity_elements, sizeof(float)));
}

void Model::State::prepare_inputs(std::size_t rows, std::size_t pages) {
    grow(inputs, checked_product(1 + pages + checked_product(rows, 1 + shape.head_width()),
                                 sizeof(float)));
}

void Model::State::grow(id<MTLBuffer> __strong& buffer, std::size_t bytes) const {
    if (buffer == nil || buffer.length < bytes) {
        buffer = nil;
        buffer = allocate(bytes);
    }
}

Tensor Model::State::slot(std::size_t index, std::size_t rows, std::size_t columns) const {
    return {scratch, plan.offsets[index] * sizeof(float), rows, columns};
}

std::vector<float> read(const Tensor& tensor) {
    const auto* start = static_cast<const std::byte*>(tensor.buffer.contents) + tensor.offset_bytes;
    const auto* values = reinterpret_cast<const float*>(start);
    return {values, values + tensor.rows * tensor.columns};
}

KeyValueCache::KeyValueCache(const Model* owner, std::size_t capacity_tokens,
                             std::shared_ptr<Storage> storage,
                             std::unique_ptr<PagedSequence> sequence)
    : owner_(owner),
      capacity_tokens_(capacity_tokens),
      committed_tokens_(sequence == nullptr ? 0 : sequence->committed_tokens()),
      storage_(std::move(storage)),
      sequence_(std::move(sequence)) {}

KeyValueCache::~KeyValueCache() = default;

void KeyValueCache::truncate(std::size_t tokens) {
    const std::scoped_lock lock(in_use_);
    if (tokens > committed_tokens_) {
        throw std::invalid_argument("cannot keep more tokens than the cache holds");
    }
    if (sequence_ != nullptr) {
        sequence_->truncate(tokens);
    }
    committed_tokens_ = tokens;
}

void KeyValueCache::publish() {
    const std::scoped_lock lock(in_use_);
    if (sequence_ != nullptr) {
        sequence_->publish();
    }
}

std::size_t KeyValueCache::storage_bytes() const {
    return storage_->buffer.length;
}

Model::Model(const ModelShape& shape, const ModelWeights& weights, Precision precision,
             const Tuning& tuning) {
    @autoreleasepool {
        state_ = std::make_unique<State>(shape, weights, precision, tuning);
    }
}

Model::~Model() = default;

std::unique_ptr<KeyValueCache> Model::create_cache(std::size_t capacity_tokens) {
    const ModelShape& shape = state_->shape;
    if (capacity_tokens == 0 || capacity_tokens > shape.max_positions) {
        throw std::invalid_argument("cache capacity must be between 1 and " +
                                    std::to_string(shape.max_positions) + " tokens");
    }
    return std::unique_ptr<KeyValueCache>(
        new KeyValueCache(this, capacity_tokens, allocate_storage(capacity_tokens)));
}

std::shared_ptr<KeyValueCache::Storage> Model::allocate_storage(std::size_t rows) const {
    const ModelShape& shape = state_->shape;
    const std::size_t layer_elements = checked_product(shape.kv_channels(), rows);
    const std::size_t key_bytes = checked_product(layer_elements, sizeof(float));
    const std::size_t value_bytes = checked_product(layer_elements, state_->stored_element_bytes);
    return std::make_shared<KeyValueCache::Storage>(KeyValueCache::Storage{
        state_->allocate(checked_product(shape.layers, checked_sum(key_bytes, value_bytes))),
        key_bytes, value_bytes, rows});
}

std::unique_ptr<PagedStorage> Model::create_paged_storage(std::size_t capacity_pages,
                                                          std::size_t tokens_per_page) {
    State& state = *state_;
    const std::scoped_lock lock(state.in_use);
    const ModelShape shape = state.shape;
    const std::size_t rows = checked_product(capacity_pages, tokens_per_page);
    if (rows == 0 || rows > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("page pool dimensions are out of range");
    }
    if (!state.paged_kernels.contains(tokens_per_page)) {
        const CacheKernels kernels = state.build_cache_kernels(tokens_per_page);
        if (state.prompt_attention_threads(kernels) >
                kernels.attend_prompt.maxTotalThreadsPerThreadgroup ||
            (state.accelerated_prompt_attention &&
             kernels.attend_prompt_accelerated.threadExecutionWidth != kMatrixLanes)) {
            throw std::runtime_error("this GPU cannot run paged attention with these settings");
        }
        state.paged_kernels.emplace(tokens_per_page, kernels);
    }
    const auto storage = allocate_storage(rows);
    storage->tokens_per_page = tokens_per_page;
    const auto scrub = [storage, shape](std::uint32_t page) {
        auto* bytes = static_cast<std::byte*>(storage->buffer.contents);
        const std::size_t pages = storage->rows / storage->tokens_per_page;
        for (std::size_t layer = 0; layer < shape.layers; ++layer) {
            const std::size_t first_value = shape.layers * storage->layer_key_bytes;
            for (const auto& [first, layer_bytes] :
                 {std::pair(layer * storage->layer_key_bytes, storage->layer_key_bytes),
                  std::pair(first_value + layer * storage->layer_value_bytes,
                            storage->layer_value_bytes)}) {
                const std::size_t head_bytes = layer_bytes / shape.kv_heads;
                const std::size_t page_bytes = head_bytes / pages;
                for (std::size_t head = 0; head < shape.kv_heads; ++head) {
                    std::memset(bytes + first + head * head_bytes + page * page_bytes,
                                kScrubbedByte, page_bytes);
                }
            }
        }
    };
    for (std::size_t page = 0; page < capacity_pages; ++page) {
        scrub(static_cast<std::uint32_t>(page));
    }
    return std::unique_ptr<PagedStorage>(
        new PagedStorage(this, shape.max_positions, storage,
                         SharedPages::create(capacity_pages, tokens_per_page, scrub)));
}

PagedStorage::PagedStorage(const Model* owner, std::size_t most_positions,
                           std::shared_ptr<KeyValueCache::Storage> storage,
                           std::shared_ptr<SharedPages> pages)
    : owner_(owner),
      most_positions_(most_positions),
      storage_(std::move(storage)),
      pages_(std::move(pages)) {}

std::span<const std::byte> PagedStorage::contents() const {
    return {static_cast<const std::byte*>(storage_->buffer.contents), storage_->buffer.length};
}

void PagedStorage::check_length(std::size_t most_tokens) const {
    if (most_tokens == 0 || most_tokens > most_positions_) {
        throw std::invalid_argument("cache capacity must be between 1 and " +
                                    std::to_string(most_positions_) + " tokens");
    }
}

std::unique_ptr<KeyValueCache> PagedStorage::open(std::size_t most_tokens) {
    check_length(most_tokens);
    return hold(most_tokens, pages_->open(most_tokens));
}

std::unique_ptr<KeyValueCache> PagedStorage::open_shared(std::size_t most_tokens,
                                                         std::span<const std::int64_t> prompt,
                                                         std::string_view scope) {
    check_length(most_tokens);
    return hold(most_tokens, pages_->open_shared(most_tokens, prompt, scope));
}

std::unique_ptr<KeyValueCache> PagedStorage::hold(std::size_t most_tokens,
                                                  std::unique_ptr<PagedSequence> sequence) {
    if (sequence == nullptr) {
        return nullptr;
    }
    return std::unique_ptr<KeyValueCache>(
        new KeyValueCache(owner_, most_tokens, storage_, std::move(sequence)));
}

std::vector<std::unique_lock<std::mutex>> Model::lock_caches(std::span<const BatchEntry> batch) {
    if (batch.empty()) {
        throw std::invalid_argument("a batch needs at least one sequence");
    }
    std::vector<KeyValueCache*> caches;
    for (const BatchEntry& entry : batch) {
        caches.push_back(entry.cache);
    }
    std::ranges::sort(caches, std::less<>{});
    if (std::ranges::adjacent_find(caches) != caches.end()) {
        throw std::invalid_argument("a cache appears twice in the batch");
    }
    std::vector<std::unique_lock<std::mutex>> locks;
    for (KeyValueCache* cache : caches) {
        locks.emplace_back(cache->in_use_);
    }
    return locks;
}

StepTiming Model::last_step() const {
    const std::scoped_lock lock(state_->in_use);
    return state_->last_step;
}

bool Model::fused_prompt_attention() const {
    return state_->fused_prompt_attention;
}

bool Model::accelerated_prompt_attention() const {
    return state_->accelerated_prompt_attention;
}

bool Model::rotary_prompt() const {
    return state_->rotary_prompt != nil;
}

bool Model::rotary_decode() const {
    return state_->rotary_decode != nil;
}

bool Model::fused_gate() const {
    return state_->project_gated != nil;
}

bool Model::profiling() const {
    const std::scoped_lock lock(state_->in_use);
    return state_->profiling;
}

void Model::set_profiling(bool enabled) {
    const std::scoped_lock lock(state_->in_use);
    state_->profiling = enabled;
}

DeviceInfo Model::device_info() const {
    const CacheKernels& kernels = state_->contiguous_kernels;
    return {state_->device.name.UTF8String, state_->device.recommendedMaxWorkingSetSize,
            state_->device.currentAllocatedSize, kernels.attend_rows.threadExecutionWidth,
            kernels.attend_rows.maxTotalThreadsPerThreadgroup,
            has_matrix_accelerators(state_->device)};
}

namespace {

template <typename State>
void encode_norm(const State& state, Submission& submission, const Tensor& x, const Tensor& gain,
                 const Tensor& y) {
    const id<MTLComputeCommandEncoder> encoder = submission.compute(state.rms_norm);
    bind(encoder, {x, gain, y});
    bind_value(encoder, narrow(x.columns), 3);
    bind_value(encoder, static_cast<float>(state.shape.norm_epsilon), 4);
    const std::size_t threads = state.rms_norm.threadExecutionWidth;
    [encoder dispatchThreadgroups:MTLSizeMake(x.rows, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

MPSMatrix* matrix(const Tensor& tensor, std::size_t element_bytes) {
    MPSMatrixDescriptor* descriptor = [MPSMatrixDescriptor
        matrixDescriptorWithRows:tensor.rows
                         columns:tensor.columns
                        rowBytes:tensor.columns * element_bytes
                        dataType:element_bytes == sizeof(float) ? MPSDataTypeFloat32
                                                                : MPSDataTypeFloat16];
    return [[MPSMatrix alloc] initWithBuffer:tensor.buffer
                                      offset:tensor.offset_bytes
                                  descriptor:descriptor];
}

template <typename State>
void encode_multiplication(State& state, Submission& submission, MPSMatrix* left, MPSMatrix* right,
                           bool transpose_right, MPSMatrix* result) {
    constexpr std::size_t kMaxCachedShapes = 64;
    const std::array<std::size_t, 4> key{result.rows, result.columns, left.columns,
                                         transpose_right};
    if (!state.multiplications.contains(key)) {
        if (state.multiplications.size() >= kMaxCachedShapes) {
            state.multiplications.clear();
        }
        state.multiplications[key] =
            [[MPSMatrixMultiplication alloc] initWithDevice:state.device
                                              transposeLeft:NO
                                             transposeRight:transpose_right
                                                 resultRows:result.rows
                                              resultColumns:result.columns
                                            interiorColumns:left.columns
                                                      alpha:1
                                                       beta:0];
    }
    [state.multiplications[key] encodeToCommandBuffer:submission.matrix_commands()
                                           leftMatrix:left
                                          rightMatrix:right
                                         resultMatrix:result];
}

template <typename State>
void encode_direct_rows(const State& state, Submission& submission, const Tensor& x,
                           const Tensor& weight, const Tensor& y) {
    for (std::size_t start = 0; start < x.rows; start += kMaxRowsPerKernel) {
        const std::size_t rows = std::min(kMaxRowsPerKernel, x.rows - start);
        const bool quantized = weight.scales != nil;
        const id<MTLComputePipelineState> pipeline =
            quantized ? state.project_rows_int8[rows - 1] : state.project_rows[rows - 1];
        const std::size_t threads =
            group_threads(pipeline, pipeline.maxTotalThreadsPerThreadgroup, kMemoryAlignment);
        const std::size_t outputs_per_group = threads / pipeline.threadExecutionWidth;
        Tensor x_rows = x;
        x_rows.offset_bytes += start * x.columns * state.stored_element_bytes;
        Tensor y_rows = y;
        y_rows.offset_bytes += start * y.columns * sizeof(float);
        const id<MTLComputeCommandEncoder> encoder = submission.compute(pipeline);
        if (quantized) {
            bind(encoder, {x_rows, weight, {weight.scales, 0, 1, 1}, y_rows});
        } else {
            bind(encoder, {x_rows, weight, y_rows});
        }
        bind_value(encoder, ProjectionShape{narrow(weight.columns), narrow(weight.rows)},
                   quantized ? 4 : 3);
        [encoder dispatchThreadgroups:MTLSizeMake((weight.rows + outputs_per_group - 1) /
                                                      outputs_per_group,
                                                  1, 1)
                threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }
}

template <typename State>
bool projects_directly(const State& state, const Tensor& x, const Tensor& weight) {
    const bool large_quantized_head =
        weight.scales != nil && weight.rows == state.shape.vocabulary_rows;
    return x.rows <= state.direct.projection || large_quantized_head;
}

template <typename State>
void encode_projection(State& state, Submission& submission, const Tensor& x, const Tensor& weight,
                       const Tensor& y, std::size_t output_bytes = sizeof(float)) {
    if (projects_directly(state, x, weight)) {
        encode_direct_rows(state, submission, x, weight, y);
        return;
    }
    if (weight.scales != nil) {
        const Tensor expanded = state.slot(kExpandedWeight, weight.rows, weight.columns);
        const id<MTLComputeCommandEncoder> encoder = submission.compute(state.expand_int8);
        bind(encoder, {weight, {weight.scales, 0, 1, 1}, expanded});
        bind_value(encoder, narrow(weight.columns), 3);
        dispatch_elements(encoder, state.expand_int8, weight.columns, weight.rows);
        encode_multiplication(state, submission, matrix(x, state.stored_element_bytes),
                              matrix(expanded, state.stored_element_bytes), true,
                              matrix(y, output_bytes));
        return;
    }
    encode_multiplication(state, submission, matrix(x, state.stored_element_bytes),
                          matrix(weight, state.stored_element_bytes), true,
                          matrix(y, output_bytes));
}

template <typename State>
void encode_gate_then_activate(State& state, Submission& submission, const Tensor& x,
                               const Tensor& weight, const Tensor& activated) {
    const bool direct = projects_directly(state, x, weight);
    const Tensor gate_up = state.slot(kGateUp, x.rows, weight.rows);
    encode_projection(state, submission, x, weight, gate_up,
                      direct ? sizeof(float) : state.stored_element_bytes);
    const id<MTLComputePipelineState> silu =
        direct ? state.silu_product : state.silu_product_stored;
    const id<MTLComputeCommandEncoder> encoder = submission.compute(silu);
    bind(encoder, {gate_up, activated});
    bind_value(encoder, narrow(activated.columns), 2);
    dispatch_elements(encoder, silu, activated.columns, activated.rows);
}

template <typename State>
void encode_bias(const State& state, Submission& submission, const Tensor& values,
                 const Tensor& bias) {
    const id<MTLComputeCommandEncoder> encoder = submission.compute(state.add_bias);
    bind(encoder, {values, bias});
    bind_value(encoder, narrow(values.columns), 2);
    dispatch_elements(encoder, state.add_bias, values.columns, values.rows);
}

template <typename State>
void encode_rotation(const State& state, Submission& submission, const Tensor& heads,
                     const Tensor& cosines, const Tensor& sines) {
    const id<MTLComputeCommandEncoder> encoder = submission.compute(state.rotate);
    bind(encoder, {heads, cosines, sines});
    bind_value(encoder, narrow(heads.columns), 3);
    bind_value(encoder, narrow(cosines.columns), 4);
    dispatch_elements(encoder, state.rotate, heads.columns / 2, heads.rows);
}

template <typename State>
void encode_qkv(State& state, Submission& submission, const Tensor& x,
                const LayerBuffers& weights, const Tensor& cosines, const Tensor& sines,
                const Tensor& q, const Tensor& k, const Tensor& v) {
    const bool decode = x.rows == 1;
    const auto rotary = decode ? state.rotary_decode : state.rotary_prompt;
    if (rotary != nil && (decode || x.rows > state.direct.projection)) {
        const auto encoder = submission.compute(rotary);
        const auto pairs = decode ? state.tuning.rotary_groups : state.tuning.rotary_pairs;
        const auto threads = decode ? pairs * kMatrixLanes : kMatrixLanes;
        encode_rotary(encoder, x, weights.q_weight, weights.q_bias, cosines, sines, q, pairs, threads);
        encode_rotary(encoder, x, weights.k_weight, weights.k_bias, cosines, sines, k, pairs, threads);
        encode_projection(state, submission, x, weights.v_weight, v);
        encode_bias(state, submission, v, weights.v_bias);
        return;
    }
    encode_projection(state, submission, x, weights.q_weight, q);
    encode_projection(state, submission, x, weights.k_weight, k);
    encode_projection(state, submission, x, weights.v_weight, v);
    encode_bias(state, submission, q, weights.q_bias);
    encode_bias(state, submission, k, weights.k_bias);
    encode_bias(state, submission, v, weights.v_bias);
    encode_rotation(state, submission, q, cosines, sines);
    encode_rotation(state, submission, k, cosines, sines);
}

struct CacheView {
    Tensor keys;
    Tensor values;
    Tensor pages;
    const CacheKernels& kernels;
};

void bind_pages(id<MTLComputeCommandEncoder> encoder, const CacheView& cache) {
    if (cache.pages.rows != 0) {
        [encoder setBuffer:cache.pages.buffer
                    offset:cache.pages.offset_bytes
                   atIndex:kPageTableIndex];
    }
}

class StepPages {
public:
    StepPages(PagedSequence* sequence, std::span<const std::int64_t> ids) : sequence_(sequence) {
        if (sequence_ != nullptr) {
            pages_ = sequence_->begin_step(ids);
        }
    }
    StepPages(StepPages&& other) noexcept
        : sequence_(std::exchange(other.sequence_, nullptr)), pages_(other.pages_) {}
    StepPages(const StepPages&) = delete;
    StepPages& operator=(const StepPages&) = delete;
    ~StepPages() { finish(false); }

    void finish(bool succeeded) {
        if (sequence_ != nullptr) {
            sequence_->finish_step(succeeded);
            sequence_ = nullptr;
        }
    }
    std::span<const PageHandle> pages() const { return pages_; }

private:
    PagedSequence* sequence_;
    std::span<const PageHandle> pages_;
};

template <typename State>
void encode_append(const State&, Submission& submission, const Tensor& k, const Tensor& v,
                   const CacheView& cache, const AttentionShape& shape) {
    const id<MTLComputePipelineState> append = cache.kernels.append_keys_and_values;
    const id<MTLComputeCommandEncoder> encoder = submission.compute(append);
    bind(encoder, {k, v, cache.keys, cache.values});
    bind_value(encoder, shape, 4);
    bind_pages(encoder, cache);
    dispatch_elements(encoder, append, k.columns, k.rows);
}

Tensor matrix_at(const Tensor& tensor, std::size_t element_offset, std::size_t element_bytes,
                 std::size_t rows, std::size_t columns) {
    return {tensor.buffer, tensor.offset_bytes + element_offset * element_bytes, rows, columns};
}

std::size_t partial_elements(std::size_t rows, std::size_t query_heads, std::size_t width,
                             std::size_t splits) {
    return (checked_product(rows * query_heads * splits, width + 2) + 3) / 4 * 4;
}

template <typename State>
void encode_direct_attention(const State& state, Submission& submission, const Tensor& q,
                             const CacheView& cache, const Tensor& attended,
                             const AttentionShape& shape, const Tensor& partials,
                             std::size_t splits) {
    const bool split = splits > 1;
    const id<MTLComputePipelineState> attend_rows = cache.kernels.attend_rows;
    const id<MTLComputeCommandEncoder> encoder = submission.compute(attend_rows);
    const std::size_t parts = q.rows * shape.query_heads * splits;
    const Tensor partial_values = matrix_at(partials, 0, sizeof(float), parts, shape.head_width);
    const Tensor partial_stats =
        matrix_at(partials, parts * shape.head_width, sizeof(float), parts, 2);
    bind(encoder, {q, cache.keys, cache.values, attended});
    bind_value(encoder, shape, 4);
    bind_value(encoder, narrow(state.tuning.decode_split_keys), 5);
    bind_pages(encoder, cache);
    const Tensor& stats_target = split ? partial_stats : attended;
    const Tensor& values_target = split ? partial_values : attended;
    [encoder setBuffer:stats_target.buffer offset:stats_target.offset_bytes atIndex:7];
    [encoder setBuffer:values_target.buffer offset:values_target.offset_bytes atIndex:8];
    const std::size_t sum_bytes = shape.head_width * sizeof(float);
    const std::size_t threads =
        group_threads(attend_rows, state.tuning.decode_threads_per_head,
                      2 * kMemoryAlignment + sum_bytes);
    const std::size_t groups = threads / attend_rows.threadExecutionWidth;
    [encoder setThreadgroupMemoryLength:groups * kMemoryAlignment atIndex:0];
    [encoder setThreadgroupMemoryLength:groups * kMemoryAlignment atIndex:1];
    [encoder setThreadgroupMemoryLength:groups * sum_bytes atIndex:2];
    [encoder dispatchThreadgroups:MTLSizeMake(shape.query_heads, q.rows, splits)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    if (split) {
        const id<MTLComputeCommandEncoder> merge = submission.compute(state.merge_rows);
        bind(merge, {partial_values, partial_stats, attended});
        bind_value(merge, narrow(splits), 3);
        dispatch_elements(merge, state.merge_rows, shape.head_width / 4,
                          q.rows * shape.query_heads);
    }
}

template <typename State>
void encode_prompt_attention(const State& state, Submission& submission, const Tensor& q,
                             const CacheView& cache, const Tensor& attended,
                             const AttentionShape& shape) {
    const bool accelerated = state.accelerated_prompt_attention;
    const id<MTLComputeCommandEncoder> encoder = submission.compute(
        accelerated ? cache.kernels.attend_prompt_accelerated : cache.kernels.attend_prompt);
    bind(encoder, {q, cache.keys, cache.values, attended});
    bind_value(encoder, shape, 4);
    bind_pages(encoder, cache);
    bind_value(encoder, narrow(q.rows), 5);
    if (accelerated) {
        const std::size_t blocks = (q.rows + kAcceleratedTileSide - 1) / kAcceleratedTileSide;
        [encoder dispatchThreadgroups:MTLSizeMake(blocks, shape.query_heads, 1)
                threadsPerThreadgroup:MTLSizeMake(kMatrixLanes, 1, 1)];
        return;
    }
    [encoder setThreadgroupMemoryLength:state.prompt_attention_bytes atIndex:0];
    const std::size_t block_rows = state.tuning.prompt_attention_rows;
    const std::size_t threads = state.prompt_attention_threads(cache.kernels);
    [encoder dispatchThreadgroups:MTLSizeMake((q.rows + block_rows - 1) / block_rows,
                                              shape.kv_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

template <typename State>
void encode_batched_attention(State& state, Submission& submission, const Tensor& q,
                              const CacheView& cache, const Tensor& attended,
                              const AttentionShape& shape, std::size_t tile_heads) {
    const std::size_t rows = q.rows;
    const std::size_t width = shape.head_width;
    const std::size_t visible_tokens = shape.cached_tokens + rows;
    const std::size_t heads_per_group = shape.query_heads / shape.kv_heads;
    const Tensor query_heads = state.slot(kQueryHeads, shape.query_heads * rows, width);
    const Tensor attended_heads = state.slot(kAttendedHeads, shape.query_heads * rows, width);
    const Tensor totals = state.slot(kTotals, shape.query_heads * rows, 1);
    const std::size_t stored_bytes = state.stored_element_bytes;

    const id<MTLComputeCommandEncoder> split = submission.compute(state.split_queries);
    bind(split, {q, query_heads});
    bind_value(split, shape, 2);
    dispatch_elements(split, state.split_queries, q.columns, rows);

    for (std::size_t head = 0; head < shape.query_heads;) {
        const std::size_t kv_head = head / heads_per_group;
        const std::size_t heads = std::min(tile_heads, (kv_head + 1) * heads_per_group - head);
        const std::size_t tile_rows = heads * rows;
        const std::size_t cache_offset = kv_head * shape.capacity_tokens * width;
        const std::size_t tile_offset = head * rows * width;
        const Tensor scores = state.slot(kScores, tile_rows, visible_tokens);
        const Tensor weights = state.slot(kWeights, tile_rows, visible_tokens);
        encode_multiplication(
            state, submission,
            matrix(matrix_at(query_heads, tile_offset, sizeof(float), tile_rows, width),
                   sizeof(float)),
            matrix(matrix_at(cache.keys, cache_offset, sizeof(float), visible_tokens, width),
                   sizeof(float)),
            true, matrix(scores, sizeof(float)));

        const id<MTLComputeCommandEncoder> softmax = submission.compute(state.causal_weights);
        bind(softmax,
             {scores, weights, matrix_at(totals, head * rows, sizeof(float), tile_rows, 1)});
        bind_value(softmax, shape, 3);
        bind_value(softmax, narrow(rows), 4);
        [softmax dispatchThreadgroups:MTLSizeMake(tile_rows, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(state.causal_weights.threadExecutionWidth, 1, 1)];

        encode_multiplication(
            state, submission, matrix(weights, stored_bytes),
            matrix(matrix_at(cache.values, cache_offset, stored_bytes, visible_tokens, width),
                   stored_bytes),
            false,
            matrix(matrix_at(attended_heads, tile_offset, sizeof(float), tile_rows, width),
                   sizeof(float)));
        head += heads;
    }

    const id<MTLComputeCommandEncoder> join = submission.compute(state.join_heads);
    bind(join, {attended_heads, totals, attended});
    bind_value(join, shape, 3);
    dispatch_elements(join, state.join_heads, attended.columns, rows);
}

struct Sequence {
    std::span<const std::int64_t> ids;
    const KeyValueCache::Storage& storage;
    bool paged;
    std::size_t cached_tokens;
    std::size_t first_row;
    std::size_t scored_rows;
    std::span<const PageHandle> pages = {};
    Tensor page_table = {};
};

struct Segment {
    const Sequence* sequence;
    std::size_t first_row;
    std::size_t rows;
    std::size_t cached_tokens;
    std::size_t scored_rows;
};

std::vector<Segment> segments_in(const std::vector<Sequence>& sequences, std::size_t start,
                                 std::size_t rows) {
    std::vector<Segment> segments;
    for (const Sequence& sequence : sequences) {
        const std::size_t sequence_end = sequence.first_row + sequence.ids.size();
        const std::size_t first = std::max(sequence.first_row, start);
        const std::size_t end = std::min(sequence_end, start + rows);
        if (first < end) {
            const std::size_t first_scored =
                std::clamp(sequence_end - sequence.scored_rows, first, end);
            segments.push_back({&sequence, first - start, end - first,
                                sequence.cached_tokens + first - sequence.first_row,
                                end - first_scored});
        }
    }
    return segments;
}

template <typename State>
void encode_residual(const State& state, Submission& submission, const Tensor& hidden,
                     const Tensor& delta, const Tensor& nonfinite_layer, std::size_t layer) {
    const id<MTLComputeCommandEncoder> encoder = submission.compute(state.add_residual);
    bind(encoder, {hidden, delta, nonfinite_layer});
    bind_value(encoder, narrow(layer), 3);
    dispatch_elements(encoder, state.add_residual, hidden.rows * hidden.columns, 1);
}

}

std::vector<float> Model::forward(std::span<const std::int64_t> ids, KeyValueCache& cache,
                                  const Recorder& record, std::size_t logit_rows) {
    if (logit_rows == 0) {
        throw std::invalid_argument("at least one row must be scored");
    }
    const BatchEntry entry{ids, &cache, logit_rows};
    return std::move(forward_batch({&entry, 1}, record)[0]);
}

std::vector<std::vector<float>> Model::forward_batch(std::span<const BatchEntry> batch,
                                                     const Recorder& record) {
    const auto started = std::chrono::steady_clock::now();
    State& state = *state_;
    const std::scoped_lock lock(state.in_use);
    const std::vector<std::unique_lock<std::mutex>> caches_in_use = lock_caches(batch);
    const ModelShape& shape = state.shape;
    std::vector<Sequence> sequences;
    std::size_t total_rows = 0;
    std::size_t total_scored = 0;
    std::size_t total_pages = 0;
    std::size_t visible_tokens = 0;
    for (const auto& [ids, cache, logit_rows] : batch) {
        if (ids.empty()) {
            throw std::invalid_argument("token IDs must not be empty");
        }
        if (logit_rows > ids.size()) {
            throw std::invalid_argument("cannot score more rows than tokens");
        }
        if (cache->owner_ != this) {
            throw std::invalid_argument("cache belongs to a different model");
        }
        if (ids.size() > cache->capacity_tokens_ - cache->committed_tokens_) {
            throw std::invalid_argument(std::to_string(ids.size()) + " rows do not fit after " +
                                        std::to_string(cache->committed_tokens_) + " of " +
                                        std::to_string(cache->capacity_tokens_) +
                                        " cached tokens");
        }
        for (const std::int64_t id : ids) {
            if (id < 0 || static_cast<std::size_t>(id) >= shape.vocabulary_rows) {
                throw std::invalid_argument("token ID is outside the vocabulary");
            }
        }
        sequences.push_back({ids, *cache->storage_, cache->sequence_ != nullptr,
                             cache->committed_tokens_, total_rows, logit_rows});
        total_rows = checked_sum(total_rows, ids.size());
        total_scored += logit_rows;
        visible_tokens = std::max(visible_tokens, cache->committed_tokens_ + ids.size());
    }
    const std::size_t rows_per_submission =
        submission_rows(state.tuning, state.fused_prompt_attention, visible_tokens);
    if (record && total_rows > rows_per_submission) {
        throw std::invalid_argument("too many rows to record activations");
    }

    const bool same_as_single_steps =
        std::ranges::any_of(batch, [](const BatchEntry& entry) { return entry.logit_rows > 1; });
    state.direct = direct_rows(state.tuning, state.precision, same_as_single_steps);

    std::vector<StepPages> steps;
    steps.reserve(batch.size());
    for (std::size_t index = 0; index < batch.size(); ++index) {
        steps.emplace_back(batch[index].cache->sequence_.get(), batch[index].ids);
        sequences[index].pages = steps.back().pages();
        total_pages += steps.back().pages().size();
    }
    @autoreleasepool {
        const std::size_t channels = shape.channels;
        const std::size_t width = shape.head_width();
        Submission submission(state.queue);
        const auto observe = [&](std::string_view name, const Tensor& tensor) {
            if (!record) {
                return;
            }
            submission.wait();
            const std::vector<float> values = read(tensor);
            record(name, ConstMatrix(values, {tensor.rows, tensor.columns}));
        };
        std::vector<std::pair<std::string, double>> stages;
        double marked_seconds = 0;
        const auto mark = [&](std::string_view name) {
            if (!state.profiling) {
                return;
            }
            submission.wait();
            const double elapsed = submission.gpu_seconds() - marked_seconds;
            marked_seconds = submission.gpu_seconds();
            const auto found = std::find_if(stages.begin(), stages.end(),
                                            [&](const auto& stage) { return stage.first == name; });
            if (found == stages.end()) {
                stages.emplace_back(name, elapsed);
            } else {
                found->second += elapsed;
            }
        };

        state.prepare(std::min(rows_per_submission, total_rows), visible_tokens);
        state.prepare_inputs(total_rows, total_pages);
        state.grow(state.outputs,
                   checked_product(checked_product(std::max<std::size_t>(total_scored, 1),
                                                   shape.vocabulary_rows),
                                   sizeof(float)));
        auto* input_words = static_cast<std::uint32_t*>(state.inputs.contents);
        std::uint32_t& first_nonfinite = input_words[0];
        first_nonfinite = kEveryLayerFinite;
        const std::size_t half_width = width / 2;
        const std::size_t cosine_start = 1 + total_rows;
        const std::size_t sine_start = cosine_start + total_rows * half_width;
        const auto input = [&](std::size_t first_word, std::size_t rows, std::size_t columns) {
            return Tensor{state.inputs, first_word * sizeof(float), rows, columns};
        };
        std::size_t page_start = sine_start + total_rows * half_width;
        for (Sequence& sequence : sequences) {
            const std::size_t rows = sequence.ids.size();
            const auto phases = [&](std::size_t first_word) {
                return Matrix({static_cast<float*>(state.inputs.contents) + first_word +
                                   sequence.first_row * half_width,
                               rows * half_width},
                              {rows, half_width});
            };
            std::ranges::transform(sequence.ids, input_words + 1 + sequence.first_row,
                                   [](std::int64_t id) { return static_cast<std::uint32_t>(id); });
            cpu::rotary_phases(sequence.cached_tokens, shape.rope_base, phases(cosine_start),
                               phases(sine_start));
            std::ranges::transform(sequence.pages, input_words + page_start,
                                   [](const PageHandle& page) { return page.id; });
            sequence.page_table = input(page_start, sequence.pages.size(), 1);
            page_start += sequence.pages.size();
        }
        const Tensor nonfinite_layer = input(0, 1, 1);
        std::size_t scored_rows = 0;

        for (std::size_t start = 0; start < total_rows; start += rows_per_submission) {
            const std::size_t rows = std::min(rows_per_submission, total_rows - start);
            const std::vector<Segment> segments = segments_in(sequences, start, rows);
            std::size_t chunk_visible = 0;
            for (const Segment& segment : segments) {
                chunk_visible = std::max(chunk_visible, segment.cached_tokens + segment.rows);
            }
            const auto splits_for = [&](const Segment& segment) -> std::size_t {
                const bool direct_attention =
                    segment.rows == 1 || segment.sequence->ids.size() <= state.direct.attention ||
                    (segment.sequence->paged && !state.fused_prompt_attention);
                if (!direct_attention || segment.rows > state.direct.attention) {
                    return 1;
                }
                return state.decode_splits(segment.cached_tokens + segment.rows);
            };
            std::size_t partial_total = 0;
            for (const Segment& segment : segments) {
                const std::size_t splits = splits_for(segment);
                if (splits > 1) {
                    partial_total +=
                        partial_elements(segment.rows, shape.query_heads, width, splits);
                }
            }
            state.prepare(rows, chunk_visible, partial_total);
            const std::size_t tile_heads =
                heads_per_tile(shape, state.tuning, rows, chunk_visible);
            const Tensor hidden = state.slot(kHidden, rows, channels);
            const Tensor id_slot = input(1 + start, rows, 1);
            const Tensor cosines = input(cosine_start + start * half_width, rows, half_width);
            const Tensor sines = input(sine_start + start * half_width, rows, half_width);

            if (state.embedding.scales == nil) {
                const id<MTLComputeCommandEncoder> encoder = submission.compute(state.embed);
                bind(encoder, {id_slot, state.embedding, hidden});
                bind_value(encoder, narrow(channels), 3);
                dispatch_elements(encoder, state.embed, channels, rows);
            } else {
                const id<MTLComputeCommandEncoder> encoder = submission.compute(state.embed_int8);
                bind(encoder,
                     {id_slot, state.embedding, {state.embedding.scales, 0, 1, 1}, hidden});
                bind_value(encoder, narrow(channels), 4);
                dispatch_elements(encoder, state.embed_int8, channels, rows);
            }
            observe("embedding", hidden);
            mark("embedding");

            for (std::size_t layer = 0; layer < shape.layers; ++layer) {
                const LayerBuffers& weights = state.layers[layer];
                const Tensor normalized = state.slot(kNormalized, rows, channels);
                encode_norm(state, submission, hidden, weights.input_norm, normalized);
                const Tensor q = state.slot(kQ, rows, channels);
                const Tensor k = state.slot(kK, rows, shape.kv_channels());
                const Tensor v = state.slot(kV, rows, shape.kv_channels());
                encode_qkv(state, submission, normalized, weights, cosines, sines, q, k, v);
                mark("query_key_value");
                observe("q_rotated", q);
                observe("k_rotated", k);
                observe("v", v);
                const Tensor attended = state.slot(kAttended, rows, channels);
                const auto part = [](const Tensor& tensor, const Segment& segment,
                                     std::size_t element_bytes) {
                    return matrix_at(tensor, segment.first_row * tensor.columns, element_bytes,
                                     segment.rows, tensor.columns);
                };
                const auto cached = [&](const Segment& segment) {
                    const Sequence& sequence = *segment.sequence;
                    const KeyValueCache::Storage& storage = sequence.storage;
                    return CacheView{
                        {storage.buffer, layer * storage.layer_key_bytes, 1, 1},
                        {storage.buffer,
                         shape.layers * storage.layer_key_bytes + layer * storage.layer_value_bytes,
                         1, 1},
                        sequence.page_table,
                        sequence.paged ? state.paged_kernels.at(storage.tokens_per_page)
                                       : state.contiguous_kernels};
                };
                const auto attention_shape = [&](const Segment& segment) {
                    return AttentionShape{narrow(shape.query_heads), narrow(shape.kv_heads),
                                          narrow(width), narrow(segment.cached_tokens),
                                          narrow(segment.sequence->storage.rows)};
                };
                for (const Segment& segment : segments) {
                    encode_append(state, submission, part(k, segment, sizeof(float)),
                                  part(v, segment, sizeof(float)), cached(segment),
                                  attention_shape(segment));
                }
                const Tensor partials = state.slot(kPartials, 1, partial_total);
                std::size_t partial_start = 0;
                for (const Segment& segment : segments) {
                    const Tensor queries = part(q, segment, sizeof(float));
                    const Tensor output = part(attended, segment, state.stored_element_bytes);
                    if (segment.rows == 1 ||
                        segment.sequence->ids.size() <= state.direct.attention ||
                        (segment.sequence->paged && !state.fused_prompt_attention)) {
                        const std::size_t splits = splits_for(segment);
                        encode_direct_attention(
                            state, submission, queries, cached(segment), output,
                            attention_shape(segment),
                            matrix_at(partials, partial_start, sizeof(float), 1, 1), splits);
                        if (splits > 1) {
                            partial_start +=
                                partial_elements(segment.rows, shape.query_heads, width, splits);
                        }
                    } else if (state.fused_prompt_attention) {
                        encode_prompt_attention(state, submission, queries, cached(segment),
                                                output, attention_shape(segment));
                    } else {
                        encode_batched_attention(state, submission, queries, cached(segment),
                                                 output, attention_shape(segment), tile_heads);
                    }
                }
                mark("attention");
                const Tensor attention_output = state.slot(kAttentionOutput, rows, channels);
                encode_projection(state, submission, attended, weights.o_weight, attention_output);
                observe("attention_output", attention_output);
                encode_residual(state, submission, hidden, attention_output, nonfinite_layer,
                                layer);
                mark("attention_projection");

                const Tensor mlp_input = state.slot(kMlpInput, rows, channels);
                encode_norm(state, submission, hidden, weights.post_attention_norm, mlp_input);
                const Tensor activated =
                    state.slot(kActivated, rows, shape.intermediate_channels);
                if (state.fuses_gate(rows)) {
                    encode_gated_projection(submission.compute(state.project_gated), mlp_input,
                                            weights.gate_up_weight, activated);
                } else {
                    encode_gate_then_activate(state, submission, mlp_input,
                                              weights.gate_up_weight, activated);
                }
                const Tensor mlp_output = state.slot(kMlpOutput, rows, channels);
                encode_projection(state, submission, activated, weights.down_weight, mlp_output);
                observe("mlp_output", mlp_output);
                encode_residual(state, submission, hidden, mlp_output, nonfinite_layer, layer);
                mark("feed_forward");
                observe("layer_output", hidden);
            }

            std::size_t chunk_scored = 0;
            for (const Segment& segment : segments) {
                const std::size_t unscored = segment.rows - segment.scored_rows;
                if (segment.scored_rows != 0) {
                    encode_norm(state, submission,
                                matrix_at(hidden, (segment.first_row + unscored) * channels,
                                          sizeof(float), segment.scored_rows, channels),
                                state.final_norm,
                                matrix_at(state.slot(kNormalized, rows, channels),
                                          chunk_scored * channels, state.stored_element_bytes,
                                          segment.scored_rows, channels));
                    chunk_scored += segment.scored_rows;
                }
            }
            if (chunk_scored != 0) {
                const Tensor logits{state.outputs,
                                    scored_rows * shape.vocabulary_rows * sizeof(float),
                                    chunk_scored, shape.vocabulary_rows};
                encode_projection(state, submission, state.slot(kNormalized, chunk_scored, channels),
                                  state.embedding, logits);
                scored_rows += chunk_scored;
                mark("head");
            }
            submission.commit();
            if (start + rows == total_rows) {
                const auto encoded = std::chrono::steady_clock::now();
                submission.wait();
                if (first_nonfinite != kEveryLayerFinite) {
                    throw NonfiniteActivation("layer " + std::to_string(first_nonfinite) +
                                              " produced a nonfinite activation");
                }
                std::vector<std::vector<float>> results;
                std::size_t first_scored = 0;
                for (const BatchEntry& entry : batch) {
                    results.push_back(read(
                        {state.outputs, first_scored * shape.vocabulary_rows * sizeof(float),
                         entry.logit_rows, shape.vocabulary_rows}));
                    first_scored += entry.logit_rows;
                }
                for (std::size_t index = 0; index < batch.size(); ++index) {
                    steps[index].finish(true);
                    batch[index].cache->committed_tokens_ += batch[index].ids.size();
                }
                const auto seconds = [](auto duration) {
                    return std::chrono::duration<double>(duration).count();
                };
                state.last_step = {seconds(encoded - started), submission.gpu_seconds(),
                                   submission.gpu_span_seconds(),
                                   seconds(std::chrono::steady_clock::now() - started),
                                   submission.submissions(), std::move(stages)};
                return results;
            }
        }
    }
    throw std::logic_error("forward pass ended without logits");
}

}

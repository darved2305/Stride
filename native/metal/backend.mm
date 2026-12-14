#include "stride/metal.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <chrono>
#include <cmath>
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
constexpr std::size_t kMaxRowsPerKernel = 8;
constexpr float kLargestInt8 = 127;
constexpr std::uint32_t kEveryLayerFinite = std::numeric_limits<std::uint32_t>::max();

struct ProjectionShape {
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
};

struct Model::State {
    State(const ModelShape& model_shape, const ModelWeights& weights, Precision storage,
          const Tuning& limits);

    double working_set_budget() const;
    id<MTLBuffer> allocate(std::size_t bytes) const;
    void grow(id<MTLBuffer> __strong& buffer, std::size_t bytes) const;
    Tensor upload(std::initializer_list<WeightTensor> stacked) const;
    Tensor upload_matrix(std::initializer_list<WeightTensor> stacked) const;
    id<MTLComputePipelineState> pipeline(NSString* name, std::uint32_t scored_rows = 1) const;
    void prepare_accelerated_attention(MTLCompileOptions* options);
    void prepare(std::size_t rows, std::size_t visible_tokens);
    void prepare_inputs(std::size_t rows);
    Tensor slot(std::size_t index, std::size_t rows, std::size_t columns) const;


    ModelShape shape;
    Tuning tuning;
    Precision precision;
    std::size_t stored_element_bytes;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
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
    id<MTLComputePipelineState> append_keys_and_values;
    id<MTLComputePipelineState> attend_rows;
    id<MTLComputePipelineState> attend_prompt;
    std::size_t prompt_attention_bytes = 0;
    bool fused_prompt_attention = false;
    id<MTLComputePipelineState> attend_prompt_accelerated = nil;
    bool accelerated_prompt_attention = false;
    id<MTLComputePipelineState> split_queries;
    id<MTLComputePipelineState> causal_weights;
    id<MTLComputePipelineState> join_heads;
    Tensor embedding;
    std::vector<LayerBuffers> layers;
    Tensor final_norm;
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

ArenaPlan plan_scratch(const ModelShape& shape, const Tuning& tuning, Precision precision,
                       bool fused_attention,
                       std::size_t rows, std::size_t visible_tokens) {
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
    lifetimes[kMlpInput] = {channels, kPostAttentionNorm, kProjectGateUp};
    lifetimes[kGateUp] = {2 * intermediate, kProjectGateUp, kActivate};
    lifetimes[kActivated] = {intermediate, kActivate, kProjectDown};
    lifetimes[kMlpOutput] = {channels, kProjectDown, kAddMlp};
    lifetimes[kQueryHeads] = {batched_channels, kAttend, kAttend};
    lifetimes[kScores] = {scores, kAttend, kAttend};
    lifetimes[kWeights] = {scores, kAttend, kAttend};
    lifetimes[kTotals] = {!materialized_scores ? 0 : checked_product(rows, shape.query_heads), kAttend,
                          kAttend};
    lifetimes[kAttendedHeads] = {batched_channels, kAttend, kAttend};
    if (precision == Precision::int8 && rows > tuning.direct_rows) {
        const std::size_t largest_matrix =
            checked_product(shape.channels, std::max(shape.channels, 2 * shape.intermediate_channels));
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
        tuning.decode_threads_per_head == 0 || tuning.quantized_group == 0 ||
        tuning.quantized_group % 4 != 0 || tuning.direct_rows == 0 ||
        tuning.prompt_attention_rows == 0 || tuning.prompt_attention_rows % kMatrixSide != 0 ||
        tuning.prompt_attention_keys == 0 || tuning.prompt_attention_keys % kMatrixSide != 0 || !(tuning.working_set_fraction > 0) ||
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
        @"stored" : storage == Precision::float32 ? @"float" : @"half",
        @"QUANTIZED_GROUP" : @(tuning.quantized_group),
        @"MAX_DIRECT_ROWS" : @(kMaxRowsPerKernel),
        @"HEAD_VECTORS" : @(shape.head_width() / 4),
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
    append_keys_and_values = pipeline(@"append_keys_and_values");
    attend_rows = pipeline(@"attend_rows");
    attend_prompt = pipeline(@"attend_prompt");
    const std::size_t width = shape.head_width();
    const std::size_t simdgroups =
        shape.query_heads / shape.kv_heads * tuning.prompt_attention_rows / kMatrixSide;
    const std::size_t lanes = attend_prompt.threadExecutionWidth;
    prompt_attention_bytes =
        2 * tuning.prompt_attention_keys * (width + 4 * kTilePaddingVectors) * sizeof(float);
    fused_prompt_attention = width % kMatrixSide == 0 && lanes == kMatrixLanes &&
                             prompt_attention_bytes <= device.maxThreadgroupMemoryLength &&
                             simdgroups * lanes <= attend_prompt.maxTotalThreadsPerThreadgroup &&
                             matrix_layout_matches(queue, pipeline(@"probe_matrix_layout"));
    prepare_accelerated_attention(options);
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
        const id<MTLLibrary> accelerated =
            [device newLibraryWithSource:@(kAcceleratedShaderSource)
                                 options:accelerated_options
                                   error:&error];
        if (accelerated == nil) {
            return;
        }
        const auto build = [&](NSString* name) {
            return [device newComputePipelineStateWithFunction:[accelerated newFunctionWithName:name]
                                                         error:&error];
        };
        const id<MTLComputePipelineState> kernel = build(@"attend_prompt_accelerated");
        const id<MTLComputePipelineState> check = build(@"check_accelerated_multiply");
        if (kernel == nil || check == nil) {
            return;
        }
        const double value_tolerance = precision == Precision::float32 ? kExactProductTolerance
                                                                       : kRelaxedProductTolerance;
        if (kernel.threadExecutionWidth != kMatrixLanes ||
            check.threadExecutionWidth != kMatrixLanes ||
            !accelerated_multiply_matches(queue, check, value_tolerance)) {
            return;
        }
        attend_prompt_accelerated = kernel;
        accelerated_prompt_attention = true;
    }
#endif
}

id<MTLComputePipelineState> Model::State::pipeline(NSString* name,
                                                    std::uint32_t scored_rows) const {
    NSError* error = nil;
    MTLFunctionConstantValues* constants = [MTLFunctionConstantValues new];
    [constants setConstantValue:&scored_rows type:MTLDataTypeUInt atIndex:0];
    const id<MTLFunction> function = [library newFunctionWithName:name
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

void Model::State::prepare(std::size_t rows, std::size_t visible_tokens) {
    plan = plan_scratch(shape, tuning, precision, fused_prompt_attention, rows, visible_tokens);
    grow(scratch, checked_product(plan.capacity_elements, sizeof(float)));
}

void Model::State::prepare_inputs(std::size_t rows) {
    grow(inputs, checked_product(1 + checked_product(rows, 1 + shape.head_width()),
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
                             std::unique_ptr<Storage> storage)
    : owner_(owner), capacity_tokens_(capacity_tokens), storage_(std::move(storage)) {}

KeyValueCache::~KeyValueCache() = default;

void KeyValueCache::truncate(std::size_t tokens) {
    const std::scoped_lock lock(in_use_);
    if (tokens > committed_tokens_) {
        throw std::invalid_argument("cannot keep more tokens than the cache holds");
    }
    committed_tokens_ = tokens;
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
    const std::size_t layer_elements = checked_product(shape.kv_channels(), capacity_tokens);
    const std::size_t key_bytes = checked_product(layer_elements, sizeof(float));
    const std::size_t value_bytes = checked_product(layer_elements, state_->stored_element_bytes);
    auto storage = std::make_unique<KeyValueCache::Storage>(KeyValueCache::Storage{
        state_->allocate(checked_product(shape.layers, key_bytes + value_bytes)), key_bytes,
        value_bytes});
    return std::unique_ptr<KeyValueCache>(
        new KeyValueCache(this, capacity_tokens, std::move(storage)));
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

bool Model::profiling() const {
    const std::scoped_lock lock(state_->in_use);
    return state_->profiling;
}

void Model::set_profiling(bool enabled) {
    const std::scoped_lock lock(state_->in_use);
    state_->profiling = enabled;
}

DeviceInfo Model::device_info() const {
    return {state_->device.name.UTF8String, state_->device.recommendedMaxWorkingSetSize,
            state_->device.currentAllocatedSize, state_->attend_rows.threadExecutionWidth,
            state_->attend_rows.maxTotalThreadsPerThreadgroup,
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
    return x.rows <= state.tuning.direct_rows || large_quantized_head;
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
void encode_append(const State& state, Submission& submission, const Tensor& k, const Tensor& v,
                   const Tensor& keys, const Tensor& values, const AttentionShape& shape) {
    const id<MTLComputeCommandEncoder> encoder = submission.compute(state.append_keys_and_values);
    bind(encoder, {k, v, keys, values});
    bind_value(encoder, shape, 4);
    dispatch_elements(encoder, state.append_keys_and_values, k.columns, k.rows);
}

template <typename State>
void encode_direct_attention(const State& state, Submission& submission, const Tensor& q,
                                 const Tensor& keys, const Tensor& values, const Tensor& attended,
                                 const AttentionShape& shape) {
    const id<MTLComputeCommandEncoder> encoder = submission.compute(state.attend_rows);
    bind(encoder, {q, keys, values, attended});
    bind_value(encoder, shape, 4);
    const std::size_t sum_bytes = shape.head_width * sizeof(float);
    const std::size_t threads =
        group_threads(state.attend_rows, state.tuning.decode_threads_per_head,
                      2 * kMemoryAlignment + sum_bytes);
    const std::size_t groups = threads / state.attend_rows.threadExecutionWidth;
    [encoder setThreadgroupMemoryLength:groups * kMemoryAlignment atIndex:0];
    [encoder setThreadgroupMemoryLength:groups * kMemoryAlignment atIndex:1];
    [encoder setThreadgroupMemoryLength:groups * sum_bytes atIndex:2];
    [encoder dispatchThreadgroups:MTLSizeMake(shape.query_heads, q.rows, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

Tensor matrix_at(const Tensor& tensor, std::size_t element_offset, std::size_t element_bytes,
                 std::size_t rows, std::size_t columns) {
    return {tensor.buffer, tensor.offset_bytes + element_offset * element_bytes, rows, columns};
}

template <typename State>
void encode_prompt_attention(const State& state, Submission& submission, const Tensor& q,
                             const Tensor& keys, const Tensor& values, const Tensor& attended,
                             const AttentionShape& shape) {
    const bool accelerated = state.accelerated_prompt_attention;
    const id<MTLComputeCommandEncoder> encoder =
        submission.compute(accelerated ? state.attend_prompt_accelerated : state.attend_prompt);
    bind(encoder, {q, keys, values, attended});
    bind_value(encoder, shape, 4);
    bind_value(encoder, narrow(q.rows), 5);
    if (accelerated) {
        const std::size_t blocks = (q.rows + kAcceleratedTileSide - 1) / kAcceleratedTileSide;
        [encoder dispatchThreadgroups:MTLSizeMake(blocks, shape.query_heads, 1)
                threadsPerThreadgroup:MTLSizeMake(kMatrixLanes, 1, 1)];
        return;
    }
    [encoder setThreadgroupMemoryLength:state.prompt_attention_bytes atIndex:0];
    const std::size_t block_rows = state.tuning.prompt_attention_rows;
    const std::size_t threads = shape.query_heads / shape.kv_heads * block_rows / kMatrixSide *
                                state.attend_prompt.threadExecutionWidth;
    [encoder dispatchThreadgroups:MTLSizeMake((q.rows + block_rows - 1) / block_rows,
                                              shape.kv_heads, 1)
            threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

template <typename State>
void encode_batched_attention(State& state, Submission& submission, const Tensor& q,
                              const Tensor& keys, const Tensor& values, const Tensor& attended,
                              const AttentionShape& shape) {
    const std::size_t rows = q.rows;
    const std::size_t width = shape.head_width;
    const std::size_t visible_tokens = shape.cached_tokens + rows;
    const std::size_t heads_per_group = shape.query_heads / shape.kv_heads;
    const std::size_t tile_heads =
        heads_per_tile(state.shape, state.tuning, rows, visible_tokens);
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
            matrix(matrix_at(keys, cache_offset, sizeof(float), visible_tokens, width),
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
            matrix(matrix_at(values, cache_offset, stored_bytes, visible_tokens, width),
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
    const auto started = std::chrono::steady_clock::now();
    State& state = *state_;
    const std::scoped_lock lock(state.in_use, cache.in_use_);
    const ModelShape& shape = state.shape;
    if (ids.empty()) {
        throw std::invalid_argument("token IDs must not be empty");
    }
    if (logit_rows == 0 || logit_rows > ids.size()) {
        throw std::invalid_argument("cannot score more rows than tokens");
    }
    if (cache.owner_ != this) {
        throw std::invalid_argument("cache belongs to a different model");
    }
    if (ids.size() > cache.capacity_tokens_ - cache.committed_tokens_) {
        throw std::invalid_argument(std::to_string(ids.size()) + " rows do not fit after " +
                                    std::to_string(cache.committed_tokens_) + " of " +
                                    std::to_string(cache.capacity_tokens_) + " cached tokens");
    }
    if (record &&
        ids.size() > submission_rows(state.tuning, state.fused_prompt_attention, cache.committed_tokens_ + ids.size())) {
        throw std::invalid_argument("too many rows to record activations");
    }
    for (const std::int64_t id : ids) {
        if (id < 0 || static_cast<std::size_t>(id) >= shape.vocabulary_rows) {
            throw std::invalid_argument("token ID is outside the vocabulary");
        }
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

        const std::size_t rows_per_submission =
            submission_rows(state.tuning, state.fused_prompt_attention, cache.committed_tokens_ + ids.size());
        const std::size_t largest_chunk = std::min(rows_per_submission, ids.size());
        state.prepare(largest_chunk, cache.committed_tokens_ + ids.size());
        state.prepare_inputs(ids.size());
        state.grow(state.outputs, checked_product(checked_product(logit_rows, shape.vocabulary_rows),
                                                  sizeof(float)));
        const std::size_t first_scored = ids.size() - logit_rows;
        auto* input_words = static_cast<std::uint32_t*>(state.inputs.contents);
        std::uint32_t& first_nonfinite = input_words[0];
        first_nonfinite = kEveryLayerFinite;
        std::transform(ids.begin(), ids.end(), input_words + 1,
                       [](std::int64_t id) { return static_cast<std::uint32_t>(id); });
        const std::size_t half_width = width / 2;
        const std::size_t cosine_start = 1 + ids.size();
        const std::size_t sine_start = cosine_start + ids.size() * half_width;
        const auto phase_matrix = [&](std::size_t first_word) {
            return Matrix({static_cast<float*>(state.inputs.contents) + first_word,
                           ids.size() * half_width},
                          {ids.size(), half_width});
        };
        cpu::rotary_phases(cache.committed_tokens_, shape.rope_base, phase_matrix(cosine_start),
                           phase_matrix(sine_start));
        const auto input = [&](std::size_t first_word, std::size_t rows, std::size_t columns) {
            return Tensor{state.inputs, first_word * sizeof(float), rows, columns};
        };
        const Tensor nonfinite_layer = input(0, 1, 1);

        for (std::size_t start = 0; start < ids.size(); start += rows_per_submission) {
            const std::size_t rows = std::min(rows_per_submission, ids.size() - start);
            const std::size_t cached_tokens = cache.committed_tokens_ + start;
            const bool last_chunk = start + rows == ids.size();
            const AttentionShape attention{narrow(shape.query_heads), narrow(shape.kv_heads),
                                           narrow(width), narrow(cached_tokens),
                                           narrow(cache.capacity_tokens_)};
            state.prepare(rows, cached_tokens + rows);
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
                const KeyValueCache::Storage& storage = *cache.storage_;
                const Tensor keys{storage.buffer, layer * storage.layer_key_bytes, 1, 1};
                const Tensor values{storage.buffer,
                                    shape.layers * storage.layer_key_bytes +
                                        layer * storage.layer_value_bytes,
                                    1, 1};

                const Tensor normalized = state.slot(kNormalized, rows, channels);
                encode_norm(state, submission, hidden, weights.input_norm, normalized);
                const Tensor q = state.slot(kQ, rows, channels);
                const Tensor k = state.slot(kK, rows, shape.kv_channels());
                const Tensor v = state.slot(kV, rows, shape.kv_channels());
                encode_projection(state, submission, normalized, weights.q_weight, q);
                encode_projection(state, submission, normalized, weights.k_weight, k);
                encode_projection(state, submission, normalized, weights.v_weight, v);
                encode_bias(state, submission, q, weights.q_bias);
                encode_bias(state, submission, k, weights.k_bias);
                encode_bias(state, submission, v, weights.v_bias);
                encode_rotation(state, submission, q, cosines, sines);
                encode_rotation(state, submission, k, cosines, sines);
                mark("query_key_value");
                observe("q_rotated", q);
                observe("k_rotated", k);
                observe("v", v);
                encode_append(state, submission, k, v, keys, values, attention);

                const Tensor attended = state.slot(kAttended, rows, channels);
                if (rows == 1 || ids.size() <= state.tuning.direct_rows) {
                    encode_direct_attention(state, submission, q, keys, values, attended,
                                                attention);
                } else {
                    if (state.fused_prompt_attention) {
                        encode_prompt_attention(state, submission, q, keys, values, attended,
                                                attention);
                    } else {
                        encode_batched_attention(state, submission, q, keys, values, attended,
                                             attention);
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
                const Tensor gate_up = state.slot(kGateUp, rows, 2 * shape.intermediate_channels);
                const bool direct = projects_directly(state, mlp_input, weights.gate_up_weight);
                encode_projection(state, submission, mlp_input, weights.gate_up_weight, gate_up,
                                  direct ? sizeof(float) : state.stored_element_bytes);
                const id<MTLComputePipelineState> silu =
                    direct ? state.silu_product : state.silu_product_stored;
                const id<MTLComputeCommandEncoder> activation = submission.compute(silu);
                const Tensor activated =
                    state.slot(kActivated, rows, shape.intermediate_channels);
                bind(activation, {gate_up, activated});
                bind_value(activation, narrow(shape.intermediate_channels), 2);
                dispatch_elements(activation, silu, shape.intermediate_channels, rows);
                const Tensor mlp_output = state.slot(kMlpOutput, rows, channels);
                encode_projection(state, submission, activated, weights.down_weight, mlp_output);
                observe("mlp_output", mlp_output);
                encode_residual(state, submission, hidden, mlp_output, nonfinite_layer, layer);
                mark("feed_forward");
                observe("layer_output", hidden);
            }

            if (start + rows > first_scored) {
                const std::size_t first = std::max(first_scored, start);
                const std::size_t scored = start + rows - first;
                const Tensor normalized = state.slot(kNormalized, scored, channels);
                encode_norm(state, submission,
                            matrix_at(hidden, (first - start) * channels, sizeof(float), scored,
                                      channels),
                            state.final_norm, normalized);
                const Tensor logits{state.outputs,
                                    (first - first_scored) * shape.vocabulary_rows * sizeof(float),
                                    scored, shape.vocabulary_rows};
                encode_projection(state, submission, normalized, state.embedding, logits);
                mark("head");
            }
            submission.commit();
            if (last_chunk) {
                const auto encoded = std::chrono::steady_clock::now();
                submission.wait();
                if (first_nonfinite != kEveryLayerFinite) {
                    throw NonfiniteActivation("layer " + std::to_string(first_nonfinite) +
                                              " produced a nonfinite activation");
                }
                std::vector<float> result =
                    read({state.outputs, 0, logit_rows, shape.vocabulary_rows});
                cache.committed_tokens_ += ids.size();
                const auto seconds = [](auto duration) {
                    return std::chrono::duration<double>(duration).count();
                };
                state.last_step = {seconds(encoded - started), submission.gpu_seconds(),
                                   submission.gpu_span_seconds(),
                                   seconds(std::chrono::steady_clock::now() - started),
                                   submission.submissions(), std::move(stages)};
                return result;
            }
        }
    }
    throw std::logic_error("forward pass ended without logits");
}

}

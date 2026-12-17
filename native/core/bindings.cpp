#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <string>
#include <utility>

#include "stride/model.hpp"
#include "stride/sampling.hpp"

#ifdef STRIDE_USE_METAL
#include "stride/metal.hpp"
#endif

namespace py = pybind11;

namespace {

using FloatArray = py::array_t<float, py::array::c_style>;
using Bf16Array = py::array_t<std::uint16_t, py::array::c_style>;
using IdArray = py::array_t<std::int64_t, py::array::c_style>;

std::shared_ptr<const void> retain(const py::object& object) {
    auto* retained = new py::object(object);
    return {static_cast<const void*>(retained), [](const void* pointer) {
                const py::gil_scoped_acquire acquire;
                delete static_cast<const py::object*>(pointer);
            }};
}

template <typename Array>
stride::WeightTensor bind_weight_array(const py::handle& value) {
    const auto array = py::reinterpret_borrow<Array>(value);
    if (array.ndim() != 1 && array.ndim() != 2) {
        throw std::invalid_argument("weights must have one or two dimensions");
    }
    const std::size_t rows = array.ndim() == 2 ? static_cast<std::size_t>(array.shape(0)) : 1;
    const auto columns = static_cast<std::size_t>(array.shape(array.ndim() - 1));
    const std::span values(array.data(), static_cast<std::size_t>(array.size()));
    return {retain(array), values, rows, columns};
}

stride::WeightTensor bind_weight(const py::handle& value) {
    if (py::isinstance<FloatArray>(value)) {
        return bind_weight_array<FloatArray>(value);
    }
    if (py::isinstance<Bf16Array>(value)) {
        return bind_weight_array<Bf16Array>(value);
    }
    throw py::type_error("weights must be C-contiguous float32 or BF16 word arrays");
}

stride::ModelWeights bind_weights(const py::object& weights) {
    stride::ModelWeights bound{bind_weight(weights.attr("embedding")), {},
                               bind_weight(weights.attr("final_norm"))};
    for (const py::handle layer : weights.attr("layers")) {
        const auto field = [&](const char* name) { return bind_weight(layer.attr(name)); };
        bound.layers.push_back({field("input_norm"), field("q_weight"), field("q_bias"),
                                field("k_weight"), field("k_bias"), field("v_weight"),
                                field("v_bias"), field("o_weight"), field("post_attention_norm"),
                                field("gate_weight"), field("up_weight"), field("down_weight")});
    }
    return bound;
}

stride::ModelShape bind_shape(const py::object& spec) {
    const auto extent = [&](const char* name) { return spec.attr(name).cast<std::size_t>(); };
    return {extent("layers"),          extent("channels"),
            extent("intermediate_channels"), extent("query_heads"),
            extent("kv_heads"),        extent("vocabulary_rows"),
            extent("max_positions"),   spec.attr("norm_epsilon").cast<double>(),
            spec.attr("rope_base").cast<double>()};
}

stride::cpu::Kernels parse_kernels(const std::string& name) {
    if (name == "scalar") {
        return stride::cpu::Kernels::scalar;
    }
    if (name == "accelerate") {
        return stride::cpu::Kernels::accelerate;
    }
    throw std::invalid_argument("unknown kernels: " + name);
}

FloatArray copy_matrix(stride::ConstMatrix source) {
    FloatArray copy({source.extent(0), source.extent(1)});
    for (std::size_t row = 0; row < source.extent(0); ++row) {
        std::copy_n(source.row(row), source.extent(1),
                    copy.mutable_data(static_cast<py::ssize_t>(row), 0));
    }
    return copy;
}

template <typename Model, typename Cache>
FloatArray score(Model& model, const IdArray& ids, Cache& cache, const py::object& record,
                 std::size_t logit_rows) {
    if (ids.ndim() != 1) {
        throw std::invalid_argument("token IDs must be one-dimensional");
    }
    const std::vector<std::int64_t> owned_ids(ids.data(), ids.data() + ids.size());
    stride::Recorder recorder;
    if (!record.is_none()) {
        recorder = [&record](std::string_view name, stride::ConstMatrix activation) {
            const py::gil_scoped_acquire acquire;
            record(py::str(name.data(), name.size()), copy_matrix(activation));
        };
    }
    std::vector<float> logits;
    {
        const py::gil_scoped_release release;
        logits = model.forward(owned_ids, cache, recorder, logit_rows);
    }
    const std::array<py::ssize_t, 2> shape{
        static_cast<py::ssize_t>(logit_rows),
        static_cast<py::ssize_t>(logits.size() / logit_rows)};
    return FloatArray(shape, logits.data());
}

template <typename Model, typename Cache>
py::object forward(Model& model, const IdArray& ids, Cache& cache, const py::object& record) {
    return score<Model, Cache>(model, ids, cache, record, 1)[py::int_(0)];
}

template <typename Storage>
auto open_shared(Storage& storage, std::size_t most_tokens,
                 const std::vector<std::int64_t>& prompt, const std::string& scope) {
    const py::gil_scoped_release release;
    return storage.open_shared(most_tokens, prompt, scope);
}

void project(const std::string& kernels, const FloatArray& x, const FloatArray& weight,
             FloatArray y) {
    if (x.ndim() != 2 || weight.ndim() != 2 || y.ndim() != 2) {
        throw std::invalid_argument("projection arrays must be two-dimensional");
    }
    const auto extent = [](const FloatArray& array, int axis) {
        return static_cast<std::size_t>(array.shape(axis));
    };
    const auto input = [&](const FloatArray& array) {
        return stride::ConstMatrix({array.data(), static_cast<std::size_t>(array.size())},
                                   {extent(array, 0), extent(array, 1)});
    };
    stride::cpu::project(parse_kernels(kernels), input(x), input(weight), {},
                         stride::Matrix({y.mutable_data(), static_cast<std::size_t>(y.size())},
                                        {extent(y, 0), extent(y, 1)}));
}

std::span<const float> one_row(const FloatArray& logits) {
    if (logits.ndim() != 1) {
        throw std::invalid_argument("logits must be one-dimensional");
    }
    return {logits.data(), static_cast<std::size_t>(logits.size())};
}

IdArray ranked_ids(const FloatArray& logits, std::size_t count) {
    const std::span<const float> row = one_row(logits);
    std::vector<std::int64_t> ids;
    {
        const py::gil_scoped_release release;
        ids = stride::sampling::ranked_ids(row, count);
    }
    return IdArray(static_cast<py::ssize_t>(ids.size()), ids.data());
}

std::size_t largest_id(const FloatArray& logits) {
    const std::span<const float> row = one_row(logits);
    const py::gil_scoped_release release;
    return stride::sampling::largest_id(row);
}

std::pair<std::size_t, double> kept_weight(const FloatArray& logits, double temperature,
                                           double min_p) {
    const std::span<const float> row = one_row(logits);
    const py::gil_scoped_release release;
    const auto kept = stride::sampling::kept_weight(row, temperature, min_p);
    return {kept.tokens, kept.total};
}


#ifdef STRIDE_USE_METAL
stride::metal::Precision parse_precision(const std::string& name) {
    if (name == "float16") {
        return stride::metal::Precision::float16;
    }
    if (name == "float32") {
        return stride::metal::Precision::float32;
    }
    if (name == "int8") {
        return stride::metal::Precision::int8;
    }
    throw std::invalid_argument("unknown precision: " + name);
}

py::list score_batch(stride::metal::Model& model, const std::vector<IdArray>& ids,
                     const std::vector<stride::metal::KeyValueCache*>& caches,
                     const std::vector<std::size_t>& logit_rows) {
    if (ids.size() != caches.size() || ids.size() != logit_rows.size()) {
        throw std::invalid_argument("a batch needs one cache and one row count per prompt");
    }
    std::vector<std::vector<std::int64_t>> owned_ids;
    for (const IdArray& sequence : ids) {
        if (sequence.ndim() != 1) {
            throw std::invalid_argument("token IDs must be one-dimensional");
        }
        owned_ids.emplace_back(sequence.data(), sequence.data() + sequence.size());
    }
    std::vector<stride::metal::BatchEntry> batch;
    for (std::size_t index = 0; index < ids.size(); ++index) {
        if (caches[index] == nullptr) {
            throw std::invalid_argument("a batch needs one cache and one row count per prompt");
        }
        batch.push_back({owned_ids[index], caches[index], logit_rows[index]});
    }
    std::vector<std::vector<float>> results;
    {
        const py::gil_scoped_release release;
        results = model.forward_batch(batch, {});
    }
    py::list arrays;
    for (std::size_t index = 0; index < results.size(); ++index) {
        const auto rows = static_cast<py::ssize_t>(logit_rows[index]);
        const auto columns =
            rows == 0 ? py::ssize_t{0} : static_cast<py::ssize_t>(results[index].size()) / rows;
        arrays.append(FloatArray({rows, columns}, results[index].data()));
    }
    return arrays;
}

void bind_metal(py::module_& module) {
    using stride::metal::DeviceInfo;
    using stride::metal::KeyValueCache;
    using stride::metal::Model;
    using stride::metal::PagedStorage;
    using stride::metal::Precision;
    using stride::metal::StepTiming;

    py::class_<DeviceInfo>(module, "MetalDeviceInfo")
        .def_readonly("name", &DeviceInfo::name)
        .def_readonly("recommended_working_set_bytes", &DeviceInfo::recommended_working_set_bytes)
        .def_readonly("allocated_bytes", &DeviceInfo::allocated_bytes)
        .def_readonly("execution_width", &DeviceInfo::execution_width)
        .def_readonly("max_threads_per_threadgroup", &DeviceInfo::max_threads_per_threadgroup)
        .def_readonly("matrix_accelerators", &DeviceInfo::matrix_accelerators);

    py::class_<StepTiming>(module, "MetalStepTiming")
        .def_readonly("encode_seconds", &StepTiming::encode_seconds)
        .def_readonly("gpu_seconds", &StepTiming::gpu_seconds)
        .def_readonly("gpu_span_seconds", &StepTiming::gpu_span_seconds)
        .def_readonly("wall_seconds", &StepTiming::wall_seconds)
        .def_readonly("submissions", &StepTiming::submissions)
        .def_property_readonly("stage_gpu_seconds", [](const StepTiming& timing) {
            py::dict stages;
            for (const auto& [name, seconds] : timing.stage_gpu_seconds) {
                stages[py::str(name)] = seconds;
            }
            return stages;
        });

    py::class_<KeyValueCache>(module, "MetalKeyValueCache")
        .def("publish", &KeyValueCache::publish, py::call_guard<py::gil_scoped_release>())
        .def("truncate", &KeyValueCache::truncate, py::arg("tokens"),
             py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("committed_tokens", &KeyValueCache::committed_tokens)
        .def_property_readonly("capacity_tokens", &KeyValueCache::capacity_tokens)
        .def_property_readonly("storage_bytes", &KeyValueCache::storage_bytes);

    py::class_<PagedStorage>(module, "MetalPagedStorage")
        .def("open", &PagedStorage::open, py::arg("most_tokens"), py::keep_alive<0, 1>())
        .def("open_shared", &open_shared<PagedStorage>, py::arg("most_tokens"),
             py::arg("prompt"), py::arg("scope"), py::keep_alive<0, 1>())
        .def("drop_idle", &PagedStorage::drop_idle, py::arg("idle_seconds"),
             py::call_guard<py::gil_scoped_release>())
        .def("idle_pages_by_scope", &PagedStorage::idle_pages_by_scope)
        .def("trim_scope", &PagedStorage::trim_scope, py::arg("scope"),
             py::arg("most_idle_pages"))
        .def("usage", &PagedStorage::usage)
        .def("contents",
             [](const PagedStorage& storage) {
                 const std::span<const std::byte> bytes = storage.contents();
                 return py::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
             })
        .def_property_readonly(
            "storage_bytes", [](const PagedStorage& storage) { return storage.contents().size(); });

    py::class_<Model>(module, "MetalModel")
        .def(py::init([](const py::object& spec, const py::object& weights,
                         const std::string& precision, const py::object& tuning) {
                 const stride::ModelShape shape = bind_shape(spec);
                 const stride::ModelWeights bound = bind_weights(weights);
                 const auto count = [&](const char* name) {
                     return tuning.attr(name).cast<std::size_t>();
                 };
                 const stride::metal::Tuning limits{
                     count("prompt_rows_per_submission"), count("attention_score_bytes"),
                     count("decode_threads_per_head"), count("decode_split_keys"),
                     count("decode_splits"), count("quantized_group"), count("direct_rows"),
                     count("direct_projection_rows"), count("direct_projection_rows_int8"),
                     count("direct_attention_rows"), count("direct_gate_rows"),
                     count("prompt_attention_rows"),
                     count("prompt_attention_keys"),
                     tuning.attr("working_set_fraction").cast<double>(),
                     tuning.attr("matrix_accelerators").cast<bool>(),
                     tuning.attr("rotary_prompt").cast<bool>(),
                     tuning.attr("rotary_decode").cast<bool>(),
                     count("rotary_pairs"), count("rotary_groups")};
                 const py::gil_scoped_release release;
                 return std::make_unique<Model>(
                     shape, bound, parse_precision(precision),
                     limits);
             }),
             py::arg("spec"), py::arg("weights"), py::arg("precision"), py::arg("tuning"))
        .def("create_cache", &Model::create_cache, py::arg("capacity_tokens"),
             py::keep_alive<0, 1>())
        .def("create_paged_storage", &Model::create_paged_storage, py::arg("capacity_pages"),
             py::arg("tokens_per_page"), py::keep_alive<0, 1>(),
             py::call_guard<py::gil_scoped_release>())
        .def("forward", &forward<Model, KeyValueCache>, py::arg("ids").noconvert(),
             py::arg("cache"), py::arg("record") = py::none())
        .def("score", &score<Model, KeyValueCache>, py::arg("ids").noconvert(), py::arg("cache"),
             py::arg("record"), py::arg("logit_rows"))
        .def("score_batch", &score_batch, py::arg("ids"), py::arg("caches"),
             py::arg("logit_rows"))
        .def("device_info", &Model::device_info)
        .def_property_readonly("last_step", &Model::last_step)
        .def_property("profiling", &Model::profiling, &Model::set_profiling)
        .def_property_readonly("fused_prompt_attention", &Model::fused_prompt_attention)
        .def_property_readonly("accelerated_prompt_attention",
                               &Model::accelerated_prompt_attention)
        .def_property_readonly("rotary_prompt", &Model::rotary_prompt)
        .def_property_readonly("rotary_decode", &Model::rotary_decode)
        .def_property_readonly("fused_gate", &Model::fused_gate);
}
#endif

}

PYBIND11_MODULE(_native, module) {
    py::register_exception_translator([](std::exception_ptr pointer) {
        try {
            if (pointer) {
                std::rethrow_exception(pointer);
            }
        } catch (const stride::NonfiniteActivation& error) {
            PyErr_SetString(PyExc_FloatingPointError, error.what());
        }
    });
    module.def("accelerate_available", &stride::cpu::accelerate_available);
    module.def("project", &project, py::arg("kernels"), py::arg("x").noconvert(),
               py::arg("weight").noconvert(), py::arg("y").noconvert());
    module.def("largest_id", &largest_id, py::arg("logits").noconvert());
    module.def("ranked_ids", &ranked_ids, py::arg("logits").noconvert(), py::arg("count"));
    module.def("kept_weight", &kept_weight, py::arg("logits").noconvert(), py::arg("temperature"),
               py::arg("min_p"));

    py::class_<stride::SequenceCache>(module, "SequenceCache")
        .def("truncate", &stride::SequenceCache::truncate, py::arg("tokens"),
             py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("committed_tokens", &stride::SequenceCache::committed_tokens)
        .def_property_readonly("capacity_tokens", &stride::SequenceCache::capacity_tokens);

    py::class_<stride::KeyValueCache, stride::SequenceCache>(module, "KeyValueCache")
        .def(py::init([](const py::object& spec, std::size_t capacity_tokens) {
                 return std::make_unique<stride::KeyValueCache>(bind_shape(spec), capacity_tokens);
             }),
             py::arg("spec"), py::arg("capacity_tokens"))
        .def_property_readonly("storage_bytes", &stride::KeyValueCache::storage_bytes);

    py::class_<stride::PoolUsage>(module, "PoolUsage")
        .def_readonly("capacity_pages", &stride::PoolUsage::capacity_pages)
        .def_readonly("free_pages", &stride::PoolUsage::free_pages)
        .def_readonly("promised_pages", &stride::PoolUsage::promised_pages)
        .def_readonly("held_pages", &stride::PoolUsage::held_pages)
        .def_readonly("draining_pages", &stride::PoolUsage::draining_pages)
        .def_readonly("unscrubbed_pages", &stride::PoolUsage::unscrubbed_pages)
        .def_readonly("most_used_pages", &stride::PoolUsage::most_used_pages)
        .def_readonly("idle_pages", &stride::PoolUsage::idle_pages);

    py::class_<stride::PagedCache, stride::SequenceCache>(module, "PagedCache")
        .def("publish", &stride::PagedCache::publish, py::call_guard<py::gil_scoped_release>());

    py::class_<stride::PagedStorage, std::shared_ptr<stride::PagedStorage>>(module,
                                                                           "PagedStorage")
        .def(py::init([](const py::object& spec, std::size_t capacity_pages,
                         std::size_t tokens_per_page) {
                 return stride::PagedStorage::create(bind_shape(spec), capacity_pages,
                                                     tokens_per_page);
             }),
             py::arg("spec"), py::arg("capacity_pages"), py::arg("tokens_per_page"))
        .def("open", &stride::PagedStorage::open, py::arg("most_tokens"))
        .def("open_shared", &open_shared<stride::PagedStorage>, py::arg("most_tokens"),
             py::arg("prompt"), py::arg("scope"))
        .def("drop_idle", &stride::PagedStorage::drop_idle, py::arg("idle_seconds"),
             py::call_guard<py::gil_scoped_release>())
        .def("idle_pages_by_scope", &stride::PagedStorage::idle_pages_by_scope)
        .def("trim_scope", &stride::PagedStorage::trim_scope, py::arg("scope"),
             py::arg("most_idle_pages"))
        .def("usage", &stride::PagedStorage::usage)
        .def_property_readonly("storage_bytes", &stride::PagedStorage::storage_bytes);

    py::class_<stride::ArenaUsage>(module, "ArenaUsage")
        .def_readonly("capacity_bytes", &stride::ArenaUsage::capacity_bytes)
        .def_readonly("planned_bytes", &stride::ArenaUsage::planned_bytes)
        .def_readonly("peak_live_bytes", &stride::ArenaUsage::peak_live_bytes)
        .def_readonly("allocations", &stride::ArenaUsage::allocations);

    py::class_<stride::Model>(module, "Model")
        .def(py::init([](const py::object& spec, const py::object& weights,
                         const std::string& kernels) {
                 return std::make_unique<stride::Model>(bind_shape(spec), bind_weights(weights),
                                                        parse_kernels(kernels));
             }),
             py::arg("spec"), py::arg("weights"), py::arg("kernels"))
        .def("forward", &forward<stride::Model, stride::SequenceCache>, py::arg("ids").noconvert(), py::arg("cache"),
             py::arg("record") = py::none())
        .def("score", &score<stride::Model, stride::SequenceCache>, py::arg("ids").noconvert(),
             py::arg("cache"), py::arg("record"), py::arg("logit_rows"))
        .def("arena_usage", &stride::Model::arena_usage);

#ifdef STRIDE_USE_METAL
    bind_metal(module);
#endif
}

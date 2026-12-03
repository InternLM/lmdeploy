// Copyright (c) OpenMMLab. All rights reserved.

#include <array>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>

#include <cuda_runtime.h>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

#include "xgrammar/compiler.h"

#include "src/turbomind/core/data_format.h"
#include "src/turbomind/core/data_type.h"
#include "src/turbomind/core/module.h"
#include "src/turbomind/core/tensor.h"
#include "src/turbomind/engine/engine_config.h"
#include "src/turbomind/engine/fingerprint.h"
#include "src/turbomind/engine/model_request.h"
#include "src/turbomind/engine/multimodal_input.h"
#include "src/turbomind/kernels/copy/copy.h"
#include "src/turbomind/kernels/gemm/convert.h"
#include "src/turbomind/kernels/gemm/gemm.h"
#include "src/turbomind/kernels/norm/norm.h"
#include "src/turbomind/models/attention_weight.h"
#include "src/turbomind/models/decoder_layer_weight.h"
#include "src/turbomind/models/delta_net_weight.h"
#include "src/turbomind/models/ffn_weight.h"
#include "src/turbomind/models/internvit/internvit_block_weight.h"
#include "src/turbomind/models/internvit/internvit_input.h"
#include "src/turbomind/models/internvit/internvit_weight.h"
#include "src/turbomind/models/layer_norm_weight.h"
#include "src/turbomind/models/linear_weight.h"
#include "src/turbomind/models/model_weight.h"
#include "src/turbomind/models/moe_weight.h"
#include "src/turbomind/models/norm_weight.h"
#include "src/turbomind/models/qwenvit/qwenvit_block_weight.h"
#include "src/turbomind/models/qwenvit/qwenvit_input.h"
#include "src/turbomind/models/qwenvit/qwenvit_weight.h"
#include "src/turbomind/models/speculative/eagle3/eagle3_weight.h"
#include "src/turbomind/models/speculative/block/block_draft_weight.h"
#include "src/turbomind/models/speculative/dflash2/dflash2_weight.h"
#include "src/turbomind/models/speculative/qwen3_5_mtp/qwen3_5_mtp_weight.h"
#include "src/turbomind/models/vision_model_weight.h"
#include "src/turbomind/python/attention_component_bindings.h"
#include "src/turbomind/python/dlpack.h"
#include "src/turbomind/python/eagle3_component_bindings.h"
#include "src/turbomind/turbomind.h"
#include "src/turbomind/utils/cuda_utils.h"
#include "src/turbomind/utils/metrics.h"

namespace py = pybind11;
namespace ft = turbomind;
using namespace pybind11::literals;

namespace turbomind::linear_attn::delta_rule {
void bind_delta_rule(pybind11::module_& m);
}

namespace turbomind::python_linear {
void bind_linear(pybind11::module_& m);
}

namespace turbomind::python {
void bind_xgrammar(pybind11::module_& m);
}

using ft::core::Tensor;

// prepare to bind container
using TensorMap = ft::core::TensorMap;
PYBIND11_MAKE_OPAQUE(TensorMap);
static const char kDlTensorCapsuleName[] = "dltensor";

DLDevice getDLDevice(const Tensor& tensor)
{
    int device_id = 0;
    if (tensor.device().type == ft::kDEVICE) {
        cudaPointerAttributes ptr_attr{};
        cudaPointerGetAttributes(&ptr_attr, tensor.raw_data());
        device_id = ptr_attr.device;
    }

    DLDevice device{kDLCPU, device_id};

    switch (tensor.device().type) {
        case ft::kCPU:
            device.device_type = DLDeviceType::kDLCPU;
            break;
        case ft::kCPUpinned:
            device.device_type = DLDeviceType::kDLCUDAHost;
            break;
        case ft::kDEVICE:
            device.device_type = DLDeviceType::kDLCUDA;
            break;
        default:
            break;
    }

    return device;
}

DLManagedTensor* ToDLPack(Tensor& tensor)
{
    DLDevice   device = getDLDevice(tensor);
    DLDataType data_type{0, 0, 1};
    using ft::data_type_v;
    switch (tensor.dtype()) {
        case data_type_v<bool>:
            data_type.code = DLDataTypeCode::kDLBool;
            data_type.bits = 8;
            break;
        case data_type_v<uint8_t>:
            data_type.code = DLDataTypeCode::kDLUInt;
            data_type.bits = 8;
            break;
        case data_type_v<uint16_t>:
            data_type.code = DLDataTypeCode::kDLUInt;
            data_type.bits = 16;
            break;
        case data_type_v<uint32_t>:
            data_type.code = DLDataTypeCode::kDLUInt;
            data_type.bits = 32;
            break;
        case data_type_v<uint64_t>:
            data_type.code = DLDataTypeCode::kDLUInt;
            data_type.bits = 64;
            break;
        case data_type_v<int8_t>:
            data_type.code = DLDataTypeCode::kDLInt;
            data_type.bits = 8;
            break;
        case data_type_v<int16_t>:
            data_type.code = DLDataTypeCode::kDLInt;
            data_type.bits = 16;
            break;
        case data_type_v<int32_t>:
            data_type.code = DLDataTypeCode::kDLInt;
            data_type.bits = 32;
            break;
        case data_type_v<int64_t>:
            data_type.code = DLDataTypeCode::kDLInt;
            data_type.bits = 64;
            break;
        case data_type_v<turbomind::half_t>:
            data_type.code = DLDataTypeCode::kDLFloat;
            data_type.bits = 16;
            break;
        case data_type_v<float>:
            data_type.code = DLDataTypeCode::kDLFloat;
            data_type.bits = 32;
            break;
        case data_type_v<double>:
            data_type.code = DLDataTypeCode::kDLFloat;
            data_type.bits = 64;
            break;
        case data_type_v<turbomind::bfloat16_t>:
            data_type.code = DLDataTypeCode::kDLBfloat;
            data_type.bits = 16;
            break;
        case data_type_v<turbomind::fp8_e4m3_t>:
            // Export as opaque uint8; consumers reinterpret (torch float8 via uint8 view).
            data_type.code = DLDataTypeCode::kDLUInt;
            data_type.bits = 8;
            break;
        default:
            break;
    }

    static_assert(sizeof(int64_t) == sizeof(tensor.shape(0)));

    Tensor*  ctx = new Tensor(tensor);
    DLTensor dl_tensor{const_cast<void*>(ctx->raw_data()),
                       device,
                       (int32_t)(ctx->ndim()),
                       data_type,
                       (int64_t*)ctx->shape().data(),
                       (int64_t*)(nullptr),
                       0};
    return new DLManagedTensor{dl_tensor, ctx, [](DLManagedTensor* dlmt) {  //
                                   delete (Tensor*)dlmt->manager_ctx;
                                   delete dlmt;
                               }};
}

ft::DeviceType getMemoryType(DLDevice device)
{
    switch (device.device_type) {
        case DLDeviceType::kDLCPU:
            return ft::DeviceType::kCPU;
        case DLDeviceType::kDLCUDAHost:
            return ft::DeviceType::kCPUpinned;
        case DLDeviceType::kDLCUDA:
            return ft::DeviceType::kDEVICE;
        default:
            throw py::value_error("unsupported DLPack device type");
    }
}

ft::DataType getDataType(DLDataType data_type)
{
    if (data_type.lanes != 1) {
        throw py::value_error("DLPack vector dtypes are not supported");
    }

    using ft::data_type_v;
    switch (data_type.code) {
        case DLDataTypeCode::kDLUInt:
            switch (data_type.bits) {
                case 8:
                    return data_type_v<uint8_t>;
                case 16:
                    return data_type_v<uint16_t>;
                case 32:
                    return data_type_v<uint32_t>;
                case 64:
                    return data_type_v<uint64_t>;
                default:
                    break;
            }
            break;
        case DLDataTypeCode::kDLInt:
            switch (data_type.bits) {
                case 8:
                    return data_type_v<int8_t>;
                case 16:
                    return data_type_v<int16_t>;
                case 32:
                    return data_type_v<int32_t>;
                case 64:
                    return data_type_v<int64_t>;
                default:
                    break;
            }
            break;
        case DLDataTypeCode::kDLFloat:
            switch (data_type.bits) {
                case 16:
                    return data_type_v<turbomind::half_t>;
                case 32:
                    return data_type_v<float>;
                case 64:
                    return data_type_v<double>;
                default:
                    break;
            }
            break;
        case DLDataTypeCode::kDLBfloat:
            if (data_type.bits == 16) {
                return data_type_v<turbomind::bfloat16_t>;
            }
            break;
        case DLDataTypeCode::kDLBool:
            if (data_type.bits == 8) {
                return data_type_v<bool>;
            }
            break;
        case DLDataTypeCode::kDLFloat8_e4m3fn:
            if (data_type.bits == 8) {
                return data_type_v<turbomind::fp8_e4m3_t>;
            }
            break;
        default:
            break;
    }
    throw py::value_error("unsupported DLPack dtype");
}

std::shared_ptr<Tensor> FromDLPack(const py::object& object)
{
    py::capsule capsule   = object.attr("__dlpack__")();
    auto*       managed   = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule.ptr(), kDlTensorCapsuleName));
    auto&       dl_tensor = managed->dl_tensor;

    const ft::core::Device device{getMemoryType(dl_tensor.device), dl_tensor.device.device_id};
    const auto             dtype = getDataType(dl_tensor.dtype);
    assert(dl_tensor.ndim > 0);
    std::vector<ft::core::ssize_t> shape(dl_tensor.shape, dl_tensor.shape + dl_tensor.ndim);
    for (const auto extent : shape) {
        if (extent <= 0) {
            throw py::value_error("DLPack tensor dimensions must be positive");
        }
    }
    std::vector<ft::core::ssize_t> stride;
    if (dl_tensor.strides) {
        stride.assign(dl_tensor.strides, dl_tensor.strides + dl_tensor.ndim);
    }
    else {
        stride.resize(dl_tensor.ndim);
        ft::core::ssize_t value = 1;
        for (int i = dl_tensor.ndim - 1; i >= 0; --i) {
            stride[i] = value;
            value *= shape[i];
        }
    }

    ft::core::Layout layout{std::move(shape), std::move(stride)};
    auto*            data = static_cast<char*>(dl_tensor.data) + dl_tensor.byte_offset;

    capsule.set_name("used_dltensor");
    std::shared_ptr<void> owner{data, [managed](void*) {
                                    if (managed->deleter) {
                                        managed->deleter(managed);
                                    }
                                }};

    return std::make_shared<Tensor>(std::move(owner), std::move(layout), dtype, device);
}

ft::core::ssize_t TorchStorageCapacityElements(py::handle source, ft::DataType dtype, ft::core::ssize_t fallback)
{
    if (!source || !py::hasattr(source, "untyped_storage") || !py::hasattr(source, "storage_offset")) {
        return fallback;
    }

    try {
        const auto elem_bytes = ft::byte_size(dtype);
        if (elem_bytes <= 0) {
            return fallback;
        }
        auto storage       = source.attr("untyped_storage")();
        auto storage_bytes = py::cast<ft::core::ssize_t>(storage.attr("nbytes")());
        auto offset        = py::cast<ft::core::ssize_t>(source.attr("storage_offset")());
        if (storage_bytes < 0 || offset < 0) {
            return fallback;
        }
        const auto offset_bytes = offset * elem_bytes;
        if (offset_bytes < 0 || offset_bytes > storage_bytes) {
            return fallback;
        }
        const auto capacity = (storage_bytes - offset_bytes) / elem_bytes;
        return capacity > fallback ? capacity : fallback;
    }
    catch (py::error_already_set& e) {
        e.restore();
        PyErr_Clear();
        return fallback;
    }
}

// Like FromDLPack, but sizes the buffer to the source storage's capacity so
// strided views (e.g. transposed destinations) can be written past cosize().
std::shared_ptr<Tensor> FromDLPackWithStrides(const py::object& object)
{
    py::capsule capsule   = object.attr("__dlpack__")();
    auto*       managed   = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule.ptr(), kDlTensorCapsuleName));
    auto&       dl_tensor = managed->dl_tensor;

    const ft::core::Device device{getMemoryType(dl_tensor.device), dl_tensor.device.device_id};
    const auto             dtype = getDataType(dl_tensor.dtype);
    assert(dl_tensor.ndim > 0);
    std::vector<ft::core::ssize_t> shape(dl_tensor.shape, dl_tensor.shape + dl_tensor.ndim);

    // Compute row-major strides if DLPack strides are NULL (contiguous tensor)
    std::vector<ft::core::ssize_t> strides;
    if (dl_tensor.strides) {
        strides.assign(dl_tensor.strides, dl_tensor.strides + dl_tensor.ndim);
    }
    else {
        strides.resize(dl_tensor.ndim);
        ft::core::ssize_t value = 1;
        for (int i = dl_tensor.ndim - 1; i >= 0; --i) {
            strides[i] = value;
            value *= shape[i];
        }
    }

    ft::core::Layout layout{std::move(shape), std::move(strides)};
    auto*            data = static_cast<char*>(dl_tensor.data) + dl_tensor.byte_offset;

    std::shared_ptr<void> owner{data, [managed](void*) {
                                    if (managed->deleter) {
                                        managed->deleter(managed);
                                    }
                                }};
    capsule.set_name("used_dltensor");

    const auto capacity =
        layout.is_contiguous() ? layout.cosize() : TorchStorageCapacityElements(object, dtype, layout.cosize());
    auto buffer = ft::core::Buffer{std::move(owner), capacity, dtype, device};
    return std::make_shared<Tensor>(std::move(buffer), std::move(layout), Tensor::PreserveBufferCapacity{});
}

static void safe_memcpy(void* dst, const void* src, size_t size)
{
    cudaPointerAttributes dat{};
    cudaPointerAttributes sat{};
    TM_CUDA_CHECK(cudaPointerGetAttributes(&dat, dst));
    TM_CUDA_CHECK(cudaPointerGetAttributes(&sat, src));
    try {
        if (dat.devicePointer && sat.devicePointer) {
            // Both can be accessed from current context
            TM_CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyDefault));
        }
        else if (dat.type == cudaMemoryTypeDevice && sat.type == cudaMemoryTypeDevice) {
            if (dat.device != sat.device) {
                // On different devices, try peer memcpy
                TM_CUDA_CHECK(cudaMemcpyPeer(dst, dat.device, src, sat.device, size));
            }
            else {
                // Same device, switch to the device first (this is unlikely)
                ft::CudaDeviceGuard guard(dat.device);
                TM_CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyDefault));
            }
        }
        else {
            // Unknown case, give it a try anyway
            TM_CUDA_CHECK(cudaMemcpy(dst, src, size, cudaMemcpyDefault));
        }
    }
    catch (...) {
        int device_id{-1};
        cudaGetDevice(&device_id);
        TM_LOG_ERROR("cudaMemcpy failed: dst=({}, {}, {}, {}), src=({}, {}, {}, {}), size={}, device={}",
                     (int)dat.type,
                     dat.device,
                     dat.devicePointer,
                     dat.hostPointer,
                     (int)sat.type,
                     sat.device,
                     sat.devicePointer,
                     sat.hostPointer,
                     size,
                     device_id);
        throw;
    }
}

namespace {

struct ScopedGIL {
    ScopedGIL(const ScopedGIL&) = delete;
    ScopedGIL& operator=(const ScopedGIL&) = delete;
    ScopedGIL(ScopedGIL&&)                 = delete;
    ScopedGIL& operator=(ScopedGIL&&) = delete;
    ScopedGIL()
    {
        state = PyGILState_Ensure();
    }
    ~ScopedGIL()
    {
        PyGILState_Release(state);
    }
    PyGILState_STATE state;
};

}  // namespace

// --- Generic config binding helper ---

template<typename Config>
void bind_config(py::module_& m, const char* name)
{
    py::class_<Config, turbomind::core::ModuleConfig> cls(m, name);
    cls.def(py::init<>());
    Config::for_each([&](const char* fname, auto member_ptr) { cls.def_readwrite(fname, member_ptr); });
    cls.def("clone", [](const Config& c) { return Config(c); });
}

template<typename T>
void bind_struct(py::module_& m, const char* name)
{
    py::class_<T> cls(m, name);
    cls.def(py::init<>());
    T::for_each([&](const char* fname, auto member_ptr) { cls.def_readwrite(fname, member_ptr); });
}

namespace turbomind {
void bind_moe_gate_v2(pybind11::module_& m);
}

PYBIND11_MODULE(_turbomind, m)
{
    turbomind::python::bind_xgrammar(m);
    py::module_ multimodal = m.def_submodule("multimodal");

    using MMInput        = ft::multimodal::Input;
    using MMModality     = ft::multimodal::Modality;
    using InternVitItem  = ft::multimodal::InternVitItem;
    using InternVitInput = ft::multimodal::InternVitInput;
    using QwenVitItem    = ft::multimodal::QwenVitItem;
    using QwenVitInput   = ft::multimodal::QwenVitInput;
    py::class_<MMInput, std::shared_ptr<MMInput>>(multimodal, "Input");
    py::enum_<MMModality>(multimodal, "Modality")
        .value("IMAGE", MMModality::kImage)
        .value("VIDEO", MMModality::kVideo)
        .value("AUDIO", MMModality::kAudio)
        .value("TIME_SERIES", MMModality::kTimeSeries)
        .export_values();
    auto fp_from_bytes = [](const py::bytes& b) -> ft::Fingerprint {
        ft::Fingerprint fp{};
        char*           buf = nullptr;
        Py_ssize_t      len = 0;
        if (PyBytes_AsStringAndSize(b.ptr(), &buf, &len) != 0) {
            throw py::error_already_set();
        }
        if (len == 0) {
            return fp;  // empty sentinel
        }
        if (len != 32) {
            throw std::invalid_argument("fingerprint must be 0 or 32 bytes (SHA-256)");
        }
        std::memcpy(fp.words.data(), buf, 32);
        return fp;
    };
    auto fp_to_bytes = [](const ft::Fingerprint& fp) -> py::bytes {
        return py::bytes(reinterpret_cast<const char*>(fp.words.data()), 32);
    };
    py::class_<QwenVitItem>(multimodal, "QwenVitItem")
        .def(py::init<>())
        .def(py::init([fp_from_bytes](MMModality              modality,
                                      std::shared_ptr<Tensor> data,
                                      int                     token_begin,
                                      int                     token_end,
                                      std::array<int, 3>      grid_thw,
                                      py::bytes               fingerprint) {
                 return QwenVitItem{modality, *data, token_begin, token_end, grid_thw, fp_from_bytes(fingerprint)};
             }),
             "modality"_a,
             "data"_a,
             "token_begin"_a,
             "token_end"_a,
             "grid_thw"_a,
             "fingerprint"_a = py::bytes())
        .def_readwrite("modality", &QwenVitItem::modality)
        .def_property(
            "data",
            [](const QwenVitItem& self) { return std::make_shared<Tensor>(self.data); },
            [](QwenVitItem& self, std::shared_ptr<Tensor> data) { self.data = *data; })
        .def_readwrite("token_begin", &QwenVitItem::token_begin)
        .def_readwrite("token_end", &QwenVitItem::token_end)
        .def_readwrite("grid_thw", &QwenVitItem::grid_thw)
        .def_property(
            "fingerprint",
            [fp_to_bytes](const QwenVitItem& self) { return fp_to_bytes(self.fingerprint); },
            [fp_from_bytes](QwenVitItem& self, py::bytes b) { self.fingerprint = fp_from_bytes(b); });
    py::class_<QwenVitInput, MMInput, std::shared_ptr<QwenVitInput>>(multimodal, "QwenVitInput")
        .def(py::init<>())
        .def(py::init<std::vector<QwenVitItem>>(), "items"_a)
        .def_readwrite("items", &QwenVitInput::items);
    py::class_<InternVitItem>(multimodal, "InternVitItem")
        .def(py::init<>())
        .def(py::init([fp_from_bytes](MMModality              modality,
                                      std::shared_ptr<Tensor> data,
                                      int                     token_begin,
                                      int                     token_end,
                                      py::bytes               fingerprint) {
                 return InternVitItem{modality, *data, token_begin, token_end, fp_from_bytes(fingerprint)};
             }),
             "modality"_a,
             "data"_a,
             "token_begin"_a,
             "token_end"_a,
             "fingerprint"_a = py::bytes())
        .def_readwrite("modality", &InternVitItem::modality)
        .def_property(
            "data",
            [](const InternVitItem& self) { return std::make_shared<Tensor>(self.data); },
            [](InternVitItem& self, std::shared_ptr<Tensor> data) { self.data = *data; })
        .def_readwrite("token_begin", &InternVitItem::token_begin)
        .def_readwrite("token_end", &InternVitItem::token_end)
        .def_property(
            "fingerprint",
            [fp_to_bytes](const InternVitItem& self) { return fp_to_bytes(self.fingerprint); },
            [fp_from_bytes](InternVitItem& self, py::bytes b) { self.fingerprint = fp_from_bytes(b); });
    py::class_<InternVitInput, MMInput, std::shared_ptr<InternVitInput>>(multimodal, "InternVitInput")
        .def(py::init<>())
        .def(py::init<std::vector<InternVitItem>>(), "items"_a)
        .def_readwrite("items", &InternVitInput::items);

    py::class_<ft::RequestMetrics, std::shared_ptr<ft::RequestMetrics>>(m, "RequestMetrics")
        .def(py::init())
        .def_property_readonly("enqueue_time",
                               [](ft::RequestMetrics& m) { return m.enqueue_time.load(std::memory_order_relaxed); })
        .def_property_readonly("scheduled_time",
                               [](ft::RequestMetrics& m) { return m.scheduled_time.load(std::memory_order_relaxed); })
        .def_property_readonly("cached_tokens",
                               [](ft::RequestMetrics& m) { return m.cached_tokens.load(std::memory_order_relaxed); });

    py::class_<ft::ScheduleMetrics, std::shared_ptr<ft::ScheduleMetrics>>(m, "ScheduleMetrics")
        .def(py::init())
        .def_readonly("total_seqs", &ft::ScheduleMetrics::total_seqs)
        .def_readonly("active_seqs", &ft::ScheduleMetrics::active_seqs)
        .def_readonly("waiting_seqs", &ft::ScheduleMetrics::waiting_seqs)
        .def_readonly("cache_usage", &ft::ScheduleMetrics::cache_usage)
        .def_readonly("prefix_cache_hit_rate", &ft::ScheduleMetrics::prefix_cache_hit_rate)
        .def_readonly("scheduler_tick", &ft::ScheduleMetrics::scheduler_tick);

    py::class_<ft::SessionParam>(m, "SessionParam")
        .def(py::init([](uint64_t id, int step) {
                 ft::SessionParam param{};
                 param.id   = id;
                 param.step = step;
                 return param;
             }),
             "id"_a,
             "step"_a)
        .def_readwrite("id", &ft::SessionParam::id)
        .def_readwrite("step", &ft::SessionParam::step);

    py::class_<ft::GenerationConfig>(m, "GenerationConfig")
        .def(py::init())
        .def_readwrite("max_new_tokens", &ft::GenerationConfig::max_new_tokens)
        .def_readwrite("min_new_tokens", &ft::GenerationConfig::min_new_tokens)
        .def_readwrite("eos_ids", &ft::GenerationConfig::eos_ids)
        .def_readwrite("stop_ids", &ft::GenerationConfig::stop_ids)
        .def_readwrite("bad_ids", &ft::GenerationConfig::bad_ids)
        .def_readwrite("top_p", &ft::GenerationConfig::top_p)
        .def_readwrite("top_k", &ft::GenerationConfig::top_k)
        .def_readwrite("min_p", &ft::GenerationConfig::min_p)
        .def_readwrite("temperature", &ft::GenerationConfig::temperature)
        .def_readwrite("repetition_penalty", &ft::GenerationConfig::repetition_penalty)
        .def_readwrite("random_seed", &ft::GenerationConfig::random_seed)
        .def_readwrite("output_logprobs", &ft::GenerationConfig::output_logprobs)
        .def_readwrite("return_ppl", &ft::GenerationConfig::return_ppl)
        .def_readwrite("output_last_hidden_state", &ft::GenerationConfig::output_last_hidden_state)
        .def_readwrite("output_logits", &ft::GenerationConfig::output_logits)
        .def("__repr__", [](const ft::GenerationConfig& c) {
            std::ostringstream oss;
            oss << c;
            return oss.str();
        });

    py::class_<ft::RequestState, std::unique_ptr<ft::RequestState>>(m, "RequestState")
        .def_readonly("status", &ft::RequestState::status)
        .def_readonly("seq_len", &ft::RequestState::seq_len)
        .def_readonly("num_drafts", &ft::RequestState::num_drafts)
        .def_readonly("num_draft_tokens", &ft::RequestState::num_draft_tokens)
        .def_readonly("num_accepted_tokens", &ft::RequestState::num_accepted_tokens)
        .def_readonly("num_accepted_tokens_per_pos", &ft::RequestState::num_accepted_tokens_per_pos);

    py::class_<ft::AtomicRequestState, std::shared_ptr<ft::AtomicRequestState>>(m, "AtomicRequestState")
        .def("consume", [](ft::AtomicRequestState& s) { return s.exchange(nullptr); });

    {
        using namespace turbomind;
        // data type
        py::enum_<ft::DataType>(m, "DataType")
            .value("TYPE_INVALID", kNull)
            .value("TYPE_BOOL", kBool)
            .value("TYPE_UINT8", kUint8)
            .value("TYPE_UINT16", kUint16)
            .value("TYPE_UINT32", kUint32)
            .value("TYPE_UINT64", kUint64)
            .value("TYPE_INT8", kInt8)
            .value("TYPE_INT16", kInt16)
            .value("TYPE_INT32", kInt32)
            .value("TYPE_INT64", kInt64)
            .value("TYPE_FP16", kFloat16)
            .value("TYPE_FP32", kFloat32)
            .value("TYPE_FP64", kFloat64)
            .value("TYPE_BF16", kBfloat16)
            .value("TYPE_FP8_E4M3", kFloat8_e4m3)
            .value("TYPE_FP4_E2M1", kFloat4_e2m1)
            .value("TYPE_UINT4", kUint4)
            .value("TYPE_GENERIC_FLOAT", kGenericFloat);

        // memory type
        py::enum_<ft::DeviceType>(m, "MemoryType")
            .value("MEMORY_CPU", ft::DeviceType::kCPU)
            .value("MEMORY_CPU_PINNED", ft::DeviceType::kCPUpinned)
            .value("MEMORY_GPU", ft::DeviceType::kDEVICE);

        // norm type
        py::enum_<ft::NormType>(m, "NormType")
            .value("NONE", ft::NormType::kNone)
            .value("LAYER_NORM", ft::NormType::kLayerNorm)
            .value("RMS_NORM", ft::NormType::kRMSNorm);
    }

    // DataFormat descriptors
    py::class_<turbomind::QuantParamDesc>(m, "QuantParamDesc")
        .def_readwrite("dtype", &turbomind::QuantParamDesc::dtype)
        .def("present", &turbomind::QuantParamDesc::present);

    py::class_<turbomind::DataFormat>(m, "DataFormat")
        .def(py::init<turbomind::DataType>(), py::arg("dtype"))
        .def(py::init<turbomind::DataType, std::vector<int>, turbomind::DataType, turbomind::DataType>(),
             py::arg("dtype"),
             py::arg("block_sizes"),
             py::arg("scales_dtype") = turbomind::kNull,
             py::arg("zeros_dtype")  = turbomind::kNull)
        .def_readwrite("dtype", &turbomind::DataFormat::dtype)
        .def_readwrite("block_sizes", &turbomind::DataFormat::block_sizes)
        .def_readwrite("scales", &turbomind::DataFormat::scales)
        .def_readwrite("zeros", &turbomind::DataFormat::zeros)
        .def("is_quantized", &turbomind::DataFormat::is_quantized)
        .def("rank", &turbomind::DataFormat::rank);

    // --- Config struct bindings ---
    py::class_<turbomind::core::ModuleConfig>(m, "ModuleConfig")
        .def_property_readonly("module_type", [](const turbomind::core::ModuleConfig& c) -> std::string {
            return std::string(c.module_type);
        });

    bind_config<turbomind::core::LinearConfig>(m, "LinearConfig");
    bind_struct<turbomind::core::RopeConfig>(m, "RopeConfig");
    bind_struct<turbomind::EngineConfig>(m, "EngineConfig");
    bind_config<turbomind::core::AttentionConfig>(m, "AttentionConfig");
    bind_config<turbomind::core::FfnConfig>(m, "FfnConfig");
    bind_config<turbomind::core::MoeConfig>(m, "MoeConfig");
    bind_config<turbomind::core::DeltaNetConfig>(m, "DeltaNetConfig");
    bind_config<turbomind::core::ModuleListConfig>(m, "ModuleListConfig");
    bind_config<turbomind::core::NormConfig>(m, "NormConfig");
    bind_config<turbomind::core::DecoderLayerConfig>(m, "DecoderLayerConfig");
    bind_config<turbomind::core::Eagle3WeightConfig>(m, "Eagle3WeightConfig");
    bind_config<turbomind::core::Qwen35MtpWeightConfig>(m, "Qwen35MtpWeightConfig");
    bind_config<turbomind::core::GroupedConvWeightConfig>(m, "GroupedConvWeightConfig");
    bind_config<turbomind::core::CandidateSelectorWeightConfig>(m, "CandidateSelectorWeightConfig");
    bind_config<turbomind::core::BlockDraftWeightConfig>(m, "BlockDraftWeightConfig");
    bind_config<turbomind::core::ModelWeightConfig>(m, "ModelWeightConfig");
    bind_config<turbomind::core::LayerNormConfig>(m, "LayerNormConfig");
    bind_config<turbomind::core::QwenVitConfig>(m, "QwenVitConfig");
    bind_config<turbomind::core::QwenVitBlockConfig>(m, "QwenVitBlockConfig");
    bind_config<turbomind::core::InternVitConfig>(m, "InternVitConfig");
    bind_config<turbomind::core::InternVitBlockConfig>(m, "InternVitBlockConfig");

    // tensor
    py::class_<Tensor, std::shared_ptr<Tensor>>(m, "Tensor")
        .def_property_readonly("where", [](const Tensor& t) { return t.device().type; })
        .def_property_readonly("type", [](const Tensor& t) { return t.dtype(); })
        .def_property_readonly("shape", [](const Tensor& t) { return t.shape(); })
        .def_property_readonly("data", [](const Tensor& t) { return t.raw_data(); })
        .def_property_readonly("byte_size", [](const Tensor& t) { return t.byte_size(); })
        .def("__bool__", [](const Tensor& t) { return t.byte_size() > 0; })
        .def(
            "copy_from",
            [](Tensor& self, const py::object& object) {
                auto src = FromDLPack(object);
                TM_CHECK_EQ(self.byte_size(), src->byte_size()) << self << " " << *src;
                safe_memcpy(self.raw_data(), src->raw_data(), self.byte_size());
            },
            "tensor"_a)
        .def(
            "copy_from",
            [](Tensor& self, const py::object& object, std::uintptr_t stream_ptr) {
                auto src = FromDLPack(object);
                TM_CUDA_CHECK(cudaMemcpyAsync(self.raw_data(),
                                              src->raw_data(),
                                              self.byte_size(),
                                              cudaMemcpyDefault,
                                              reinterpret_cast<cudaStream_t>(stream_ptr)));
            },
            "tensor"_a,
            "stream_ptr"_a)
        .def(
            "__dlpack__",
            [](Tensor& self, long stream) {
                DLManagedTensor* managed = ToDLPack(self);
                return py::capsule(managed, kDlTensorCapsuleName, [](PyObject* object) {
                    DLManagedTensor* managed =
                        static_cast<DLManagedTensor*>(PyCapsule_GetPointer(object, kDlTensorCapsuleName));
                    if (managed) {
                        managed->deleter(managed);
                    }
                    else {
                        // The tensor has been deleted. Clear any error from
                        // PyCapsule_GetPointer.
                        PyErr_Clear();
                    }
                });
            },
            "stream"_a = 0)
        .def("__dlpack_device__",
             [](const Tensor& self) {
                 auto device = getDLDevice(self);
                 return std::tuple<int, int>(int(device.device_type), device.device_id);
             })
        .def("t", [](const Tensor& self) { return std::make_shared<Tensor>(self.t()); })
        .def(
            "reinterpret",
            [](const Tensor& self, ft::DataType dtype, std::vector<ft::core::ssize_t> shape) {
                ft::core::Layout layout{std::move(shape)};
                auto             buffer = self.buffer().view(dtype);
                if (buffer.size() != layout.cosize()) {
                    throw py::value_error("reinterpret requires the source and destination to have the same byte size");
                }
                return std::make_shared<Tensor>(std::move(buffer), std::move(layout));
            },
            "dtype"_a,
            "shape"_a);
    m.def("from_dlpack", &FromDLPack, "tensor"_a);
    m.def("from_dlpack_with_strides", &FromDLPackWithStrides, "tensor"_a);
    m.def(
        "generic_copy_on_stream",
        [](std::shared_ptr<Tensor> src, std::shared_ptr<Tensor> dst, std::uintptr_t stream_ptr) {
            using ft::core::GenericCopy;
            GenericCopy(*src, *dst, reinterpret_cast<cudaStream_t>(stream_ptr));
        },
        "src"_a,
        "dst"_a,
        "stream_ptr"_a);

    py::bind_map<TensorMap, std::shared_ptr<TensorMap>>(m, "TensorMap");

    using ft::ModelRequest;
    py::class_<ModelRequest>(m, "ModelRequest")
        .def(
            "forward",
            [](ModelRequest*               model_request,
               std::shared_ptr<TensorMap>  input_tensors,
               std::shared_ptr<MMInput>    mm_inputs,
               const ft::SessionParam&     session,
               const ft::GenerationConfig& gen_cfg,
               bool                        stream_output,
               bool                        enable_metrics,
               std::function<void()>       cb) {
                ModelRequest::InputParam param{};
                param.tensors        = std::move(input_tensors);
                param.mm_inputs      = std::move(mm_inputs);
                param.session        = session;
                param.gen_cfg        = gen_cfg;
                param.stream_output  = stream_output;
                param.enable_metrics = enable_metrics;

                auto ret = model_request->Forward(std::move(param), [cb = std::move(cb)]() {
                    try {
                        cb();
                    }
                    catch (const py::error_already_set& e) {
                        std::cerr << e.what() << std::endl;
                    }
                });
                return std::make_tuple(std::move(ret.tensors), std::move(ret.state), std::move(ret.metrics));
            },
            py::call_guard<py::gil_scoped_release>(),
            "input_tensors"_a,
            "mm_inputs"_a,
            "session"_a,
            "gen_cfg"_a,
            "stream_output"_a,
            "enable_metrics"_a,
            "cb"_a)
        .def(
            "cancel",
            [](ModelRequest* model_request) {
                model_request->Cancel();  //
            },
            py::call_guard<py::gil_scoped_release>())
        .def(
            "set_grammar",
            [](ModelRequest* model_request, const xgrammar::CompiledGrammar& grammar) {
                TM_LOG_INFO("Set grammar for model_request");
                model_request->setGrammar(grammar);
            },
            py::call_guard<py::gil_scoped_release>(),
            "grammar"_a);

    // Python context manager wrapper for ContextGuard.
    // Stores copies of Stream + Allocator(s); constructs the real guard
    // in-place on __enter__ and destroys it on __exit__.
    struct PyContextGuard {
        ft::core::Stream                        stream;
        ft::core::Allocator                     host;
        ft::core::Allocator                     device;
        bool                                    has_device{false};
        std::unique_ptr<ft::core::ContextGuard> guard;

        // existing TurboMind path: stream + single allocator
        PyContextGuard(ft::core::Stream s, ft::core::Allocator a):
            stream(std::move(s)), host(std::move(a)), device{}, has_device(false)
        {
        }

        // harness / standalone path: stream + host + device (test_gemm_v2 shape)
        PyContextGuard(ft::core::Stream s, ft::core::Allocator h, ft::core::Allocator d):
            stream(std::move(s)), host(std::move(h)), device(std::move(d)), has_device(true)
        {
        }

        void enter()
        {
            if (has_device) {
                guard = std::make_unique<ft::core::ContextGuard>(stream, host, device);
            }
            else {
                guard = std::make_unique<ft::core::ContextGuard>(stream, host);
            }
        }
        void exit()
        {
            guard.reset();
        }
    };

    py::class_<PyContextGuard>(m, "ContextGuard")
        .def("__enter__",
             [](PyContextGuard& g) -> PyContextGuard& {
                 g.enter();
                 return g;
             })
        .def("__exit__", [](PyContextGuard& g, py::object, py::object, py::object) { g.exit(); })
        .def_property_readonly(
            "stream_ptr",
            [](const PyContextGuard& g) { return reinterpret_cast<std::uintptr_t>(g.stream.handle()); },
            "Underlying cudaStream_t as an integer (for torch.cuda.ExternalStream).");

    m.def(
        "create_device_context",
        [](std::uintptr_t stream_ptr) {
            auto stream = ft::core::Stream::borrow(reinterpret_cast<cudaStream_t>(stream_ptr));
            return std::make_unique<PyContextGuard>(
                stream, ft::core::Allocator{ft::kCPU}, ft::core::Allocator{stream, true});
        },
        "stream_ptr"_a,
        "Create a ContextGuard over a caller-owned CUDA stream and the device default memory pool. The caller retains stream ownership.");

    // Param — lightweight handle to a Module parameter slot
    py::class_<ft::core::Param>(m, "Param")
        .def(
            "alloc",
            [](ft::core::Param& p, std::vector<size_t> shape, ft::DataType dtype) {
                return std::make_shared<Tensor>(p.alloc(shape, dtype));
            },
            "shape"_a,
            "dtype"_a)
        .def("get", [](ft::core::Param& p) { return std::make_shared<Tensor>(p.get()); })
        .def(
            "set", [](ft::core::Param& p, std::shared_ptr<Tensor> t) { p.set(t ? *t : Tensor{}); }, "tensor"_a)
        .def("__bool__", [](ft::core::Param& p) { return static_cast<bool>(p); });

    // Module class — navigation and allocation interface
    py::class_<ft::core::Module>(m, "Module")
        .def(
            "get",
            [](ft::core::Module& m, const std::string& segment) -> ft::core::Module* { return m.get(segment); },
            py::return_value_policy::reference,
            "segment"_a)
        .def(
            "param",
            [](ft::core::Module& m, const std::string& name) -> ft::core::Param { return m.param(name); },
            "name"_a)
        .def("prepare", [](ft::core::Module& m) { m.prepare(); })
        .def(
            "child",
            [](ft::core::Module& m, const std::string& name) -> ft::core::Module* { return m.child(name); },
            py::return_value_policy::reference,
            "name"_a)
        // Config-based create_child: accepts any ModuleConfig subclass
        .def(
            "create_child",
            [](ft::core::Module&              m,
               const std::string&             name,
               turbomind::core::ModuleConfig& config) -> ft::core::Module* { return m.create_child(name, config); },
            py::return_value_policy::reference,
            "name"_a,
            "config"_a)
        .def("type", [](ft::core::Module& m) -> const char* { return m.type(); })
        .def("full_path", [](ft::core::Module& m) -> std::string { return m.full_path(); })
        .def(
            "__getitem__",
            [](ft::core::Module& m, const std::string& key) -> ft::core::Module* { return m.get(key); },
            py::return_value_policy::reference)
        .def(
            "__getitem__",
            [](ft::core::Module& m, int idx) -> ft::core::Module* { return m.get(std::to_string(idx)); },
            py::return_value_policy::reference)
        // Deferred parent binding — transfer ownership of a previously created module
        .def(
            "add_child_raw",
            [](ft::core::Module& parent, const std::string& name, ft::core::Module* child) -> ft::core::Module* {
                auto owned = std::unique_ptr<ft::core::Module>(child);
                return parent.add_child(name, std::move(owned));
            },
            py::return_value_policy::reference,
            "name"_a,
            "child"_a)
        // Wire a meta-MoE layer weight to its shared routed pack (non-owning)
        .def(
            "set_meta_pack",
            [](ft::core::Module& m, ft::core::Module* pack) {
                auto& moe = dynamic_cast<ft::MoeWeight&>(m);
                moe.set_meta_pack(dynamic_cast<ft::MoeWeight*>(pack));
            },
            "pack"_a);

    // Standalone module creation (no parent needed)
    m.def(
        "create_module",
        [](turbomind::core::ModuleConfig& config) -> ft::core::Module* {
            auto mod = ft::core::Module::create(config);
            return mod.release();
        },
        py::return_value_policy::reference,
        "config"_a);

    // LinearWeight is fully bound in bind_linear() (after Module is registered).

    // transformer model
    using ft::TurboMind;
    py::class_<TurboMind, std::shared_ptr<TurboMind>>(m, "TurboMind")
        .def_static(
            "create",
            [](std::string model_dir, turbomind::EngineConfig config) -> std::shared_ptr<TurboMind> {
                auto gil_factory = [] {  //
                    // erase the type
                    return std::static_pointer_cast<void>(std::make_shared<ScopedGIL>());
                };
                auto no_gil_deleter = [](TurboMind* ptr) {
                    pybind11::gil_scoped_release release;
                    delete ptr;
                };

                std::shared_ptr<TurboMind> model(new TurboMind(model_dir, std::move(config), gil_factory),
                                                 no_gil_deleter);
                return model;
            },
            "model_dir"_a,
            "engine_config"_a)
        .def(
            "create_request",
            [](TurboMind* model) { return model->CreateRequest(); },
            py::call_guard<py::gil_scoped_release>())
        .def("create_context", &TurboMind::CreateContext, py::call_guard<py::gil_scoped_release>(), "index"_a)
        .def(
            "create_root",
            [](TurboMind* model, int index) -> ft::core::Module* { return model->CreateRoot(index); },
            py::return_value_policy::reference,
            py::call_guard<py::gil_scoped_release>(),
            "index"_a)
        .def(
            "root",
            [](TurboMind* model, int index) -> ft::core::Module* { return model->root(index); },
            py::return_value_policy::reference,
            "index"_a)
        .def(
            "context",
            [](ft::TurboMind* model, int index) -> std::unique_ptr<PyContextGuard> {
                auto [stream, alloc] = model->weight_context(index);
                return std::make_unique<PyContextGuard>(std::move(stream), std::move(alloc));
            },
            "index"_a)
        .def("gemm", &TurboMind::gemm, py::return_value_policy::reference, "index"_a)
        .def(
            "process_weight",
            [](TurboMind* model, int index) { model->ProcessWeights(index); },
            py::call_guard<py::gil_scoped_release>(),
            "index"_a)
        .def(
            "create_engine",
            [](TurboMind* model, int index) { model->CreateEngine(index); },
            py::call_guard<py::gil_scoped_release>(),
            "index"_a)
        .def(
            "get_schedule_metrics",
            [](TurboMind* model, int index) { return model->GetScheduleMetrics(index); },
            py::call_guard<py::gil_scoped_release>(),
            "index"_a)
        .def("is_dummy_node", [](TurboMind* model) { return model->is_dummy_node(); })
        .def("attn_tp_rank", &TurboMind::GetAttnTpRank, "index"_a)
        .def("mlp_tp_rank", &TurboMind::GetMlpTpRank, "index"_a)
        .def("ep_rank", &TurboMind::GetEpRank, "index"_a)
        .def("model_tp_rank", &TurboMind::GetModelTpRank, "index"_a);

    turbomind::linear_attn::delta_rule::bind_delta_rule(m);
    turbomind::python_linear::bind_linear(m);
    turbomind::bind_moe_gate_v2(m);
    turbomind::python::BindSpeculativeSampling(m);
    turbomind::python::BindDraftCarry(m);
    turbomind::python::BindDflash2Kernels(m);
    turbomind::python::BindTargetHiddenProjection(m);
    turbomind::python::BindSpeculativeSequence(m);
    turbomind::python::BindVerificationAttention(m);
}

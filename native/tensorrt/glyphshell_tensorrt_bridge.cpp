#include "glyphshell_runtime_abi.h"

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>

#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <string>

#if defined(_WIN32)
#define GLYPHSHELL_EXPORT extern "C"
#else
#define GLYPHSHELL_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace
{
class ProbeLogger final : public nvinfer1::ILogger
{
public:
    void log(Severity severity, char const* message) noexcept override
    {
        if (severity <= Severity::kERROR && message != nullptr)
        {
            mLastError = message;
        }
    }

    std::string const& lastError() const noexcept
    {
        return mLastError;
    }

private:
    std::string mLastError;
};

template <typename T>
struct TensorRtDelete
{
    void operator()(T* value) const noexcept
    {
        delete value;
    }
};

class CudaStreamOwner final
{
public:
    ~CudaStreamOwner() noexcept
    {
        if (mValue != nullptr)
        {
            cudaStreamDestroy(mValue);
        }
    }

    cudaStream_t* address() noexcept { return &mValue; }
    cudaStream_t get() const noexcept { return mValue; }

private:
    cudaStream_t mValue{};
};

class CudaMemoryOwner final
{
public:
    ~CudaMemoryOwner() noexcept
    {
        if (mValue != nullptr)
        {
            cudaFree(mValue);
        }
    }

    void** address() noexcept { return &mValue; }
    void* get() const noexcept { return mValue; }

private:
    void* mValue{};
};

struct TensorRtEngineState final
{
    ProbeLogger logger;
    int32_t deviceId{};
    std::unique_ptr<nvinfer1::IRuntime, TensorRtDelete<nvinfer1::IRuntime>> runtime;
    std::unique_ptr<nvinfer1::ICudaEngine, TensorRtDelete<nvinfer1::ICudaEngine>> engine;
};

struct TensorRtEngineHandle final
{
    std::shared_ptr<TensorRtEngineState> state;
};

struct TensorRtContextHandle final
{
    std::shared_ptr<TensorRtEngineState> state;
    std::unique_ptr<nvinfer1::IExecutionContext, TensorRtDelete<nvinfer1::IExecutionContext>> context;
};

glyphshell_runtime_result success() noexcept
{
    return {};
}

glyphshell_runtime_result failure(
    int32_t status,
    glyphshell_runtime_error_category category,
    std::string const& detail,
    bool recoverable = false) noexcept
{
    glyphshell_runtime_result result{};
    result.status_code = status;
    result.error_category = category;
    result.native_diagnostic_id = static_cast<uint64_t>(status < 0 ? -static_cast<int64_t>(status) : status);
    result.recoverable = recoverable ? 1U : 0U;

    if (!detail.empty())
    {
        auto* copy = static_cast<uint8_t*>(std::malloc(detail.size() + 1));
        if (copy != nullptr)
        {
            std::memcpy(copy, detail.data(), detail.size());
            copy[detail.size()] = 0;
            result.detail_utf8 = copy;
        }
    }

    return result;
}

glyphshell_runtime_result cudaFailure(char const* operation, cudaError_t error) noexcept
{
    std::string detail(operation);
    detail.append(": ");
    detail.append(cudaGetErrorString(error));
    return failure(static_cast<int32_t>(error), GLYPHSHELL_RUNTIME_ERROR_PROVIDER_UNAVAILABLE, detail, true);
}

template <typename TAction>
glyphshell_runtime_result protectNative(int32_t status, char const* operation, TAction&& action) noexcept
{
    try
    {
        return action();
    }
    catch (std::bad_alloc const&)
    {
        return failure(status, GLYPHSHELL_RUNTIME_ERROR_OUT_OF_MEMORY,
            std::string(operation) + " allocation failed.", true);
    }
    catch (std::exception const& exception)
    {
        return failure(status, GLYPHSHELL_RUNTIME_ERROR_NATIVE_FAILURE,
            std::string(operation) + ": " + exception.what());
    }
    catch (...)
    {
        return failure(status, GLYPHSHELL_RUNTIME_ERROR_NATIVE_FAILURE,
            std::string(operation) + " failed with an unknown native exception.");
    }
}

char const* tensorName(uint8_t const* value) noexcept
{
    return reinterpret_cast<char const*>(value);
}

nvinfer1::Dims readDimensions(int64_t const* dimensions, int32_t rank)
{
    nvinfer1::Dims result{};
    result.nbDims = rank;
    for (int32_t index = 0; index < rank; ++index)
    {
        result.d[index] = dimensions[index];
    }
    return result;
}

void writeDimensions(nvinfer1::Dims const& source, int64_t* destination) noexcept
{
    for (int32_t index = 0; index < source.nbDims; ++index)
    {
        destination[index] = source.d[index];
    }
}
} // namespace

GLYPHSHELL_EXPORT void glyphshell_runtime_result_release(glyphshell_runtime_result* result)
{
    if (result == nullptr)
    {
        return;
    }

    std::free(const_cast<uint8_t*>(result->detail_utf8));
    *result = {};
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_probe(
    int32_t device_id,
    glyphshell_tensorrt_probe_report* report)
{
    if (report == nullptr || report->struct_size != sizeof(glyphshell_tensorrt_probe_report))
    {
        return failure(-1, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT probe report is null or has an incompatible struct size.");
    }

    try
    {
        glyphshell_tensorrt_probe_report observed{};
        observed.struct_size = sizeof(observed);
        observed.abi_version = GLYPHSHELL_TENSORRT_ABI_VERSION;
        observed.tensor_rt_compile_version = NV_TENSORRT_VERSION;
        observed.tensor_rt_runtime_version = getInferLibVersion();
        observed.device_id = device_id;

        cudaError_t cudaStatus = cudaDriverGetVersion(&observed.cuda_driver_version);
        if (cudaStatus != cudaSuccess)
        {
            return cudaFailure("cudaDriverGetVersion", cudaStatus);
        }
        cudaStatus = cudaRuntimeGetVersion(&observed.cuda_runtime_version);
        if (cudaStatus != cudaSuccess)
        {
            return cudaFailure("cudaRuntimeGetVersion", cudaStatus);
        }
        cudaStatus = cudaSetDevice(device_id);
        if (cudaStatus != cudaSuccess)
        {
            return cudaFailure("cudaSetDevice", cudaStatus);
        }

        cudaDeviceProp properties{};
        cudaStatus = cudaGetDeviceProperties(&properties, device_id);
        if (cudaStatus != cudaSuccess)
        {
            return cudaFailure("cudaGetDeviceProperties", cudaStatus);
        }
        observed.compute_major = properties.major;
        observed.compute_minor = properties.minor;
        observed.total_device_memory_bytes = properties.totalGlobalMem;

        ProbeLogger logger;
        if (!initLibNvInferPlugins(&logger, ""))
        {
            return failure(-2, GLYPHSHELL_RUNTIME_ERROR_PROVIDER_UNAVAILABLE,
                "TensorRT standard plugin registration failed.", true);
        }
        std::unique_ptr<nvinfer1::IRuntime, TensorRtDelete<nvinfer1::IRuntime>> runtime(
            nvinfer1::createInferRuntime(logger));
        if (!runtime)
        {
            return failure(-3, GLYPHSHELL_RUNTIME_ERROR_PROVIDER_UNAVAILABLE,
                logger.lastError().empty() ? "TensorRT runtime creation returned null." : logger.lastError(), true);
        }
        observed.runtime_created = 1U;

        std::unique_ptr<nvinfer1::IBuilder, TensorRtDelete<nvinfer1::IBuilder>> builder(
            nvinfer1::createInferBuilder(logger));
        if (!builder)
        {
            return failure(-4, GLYPHSHELL_RUNTIME_ERROR_PROVIDER_UNAVAILABLE,
                logger.lastError().empty() ? "TensorRT builder creation returned null." : logger.lastError(), true);
        }
        observed.builder_created = 1U;
        observed.fast_fp16 = builder->platformHasFastFp16() ? 1U : 0U;
        observed.fast_int8 = builder->platformHasFastInt8() ? 1U : 0U;

        *report = observed;
        return success();
    }
    catch (std::bad_alloc const&)
    {
        return failure(-4, GLYPHSHELL_RUNTIME_ERROR_OUT_OF_MEMORY, "TensorRT probe allocation failed.", true);
    }
    catch (std::exception const& exception)
    {
        return failure(-5, GLYPHSHELL_RUNTIME_ERROR_NATIVE_FAILURE, exception.what());
    }
    catch (...)
    {
        return failure(-6, GLYPHSHELL_RUNTIME_ERROR_NATIVE_FAILURE, "TensorRT probe failed with an unknown native exception.");
    }
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_identity_execute(
    int32_t device_id,
    float const* input,
    float* output,
    int32_t element_count)
{
    if (input == nullptr || output == nullptr || element_count <= 0 || element_count > (1 << 20))
    {
        return failure(-20, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT identity canary requires non-null buffers and 1..1048576 elements.");
    }

    try
    {
        cudaError_t cudaStatus = cudaSetDevice(device_id);
        if (cudaStatus != cudaSuccess)
        {
            return cudaFailure("cudaSetDevice", cudaStatus);
        }

        ProbeLogger logger;
        if (!initLibNvInferPlugins(&logger, ""))
        {
            return failure(-21, GLYPHSHELL_RUNTIME_ERROR_PROVIDER_UNAVAILABLE,
                "TensorRT standard plugin registration failed.", true);
        }
        std::unique_ptr<nvinfer1::IBuilder, TensorRtDelete<nvinfer1::IBuilder>> builder(
            nvinfer1::createInferBuilder(logger));
        if (!builder)
        {
            return failure(-21, GLYPHSHELL_RUNTIME_ERROR_PROVIDER_UNAVAILABLE,
                logger.lastError().empty() ? "TensorRT canary builder creation returned null." : logger.lastError(), true);
        }
        std::unique_ptr<nvinfer1::INetworkDefinition, TensorRtDelete<nvinfer1::INetworkDefinition>> network(
            builder->createNetworkV2(0U));
        std::unique_ptr<nvinfer1::IBuilderConfig, TensorRtDelete<nvinfer1::IBuilderConfig>> config(
            builder->createBuilderConfig());
        if (!network || !config)
        {
            return failure(-22, GLYPHSHELL_RUNTIME_ERROR_NATIVE_FAILURE,
                "TensorRT canary network or builder-config creation returned null.");
        }

        nvinfer1::Dims inputDimensions{};
        inputDimensions.nbDims = 2;
        inputDimensions.d[0] = 1;
        inputDimensions.d[1] = element_count;
        nvinfer1::ITensor* inputTensor = network->addInput("input", nvinfer1::DataType::kFLOAT, inputDimensions);
        nvinfer1::IIdentityLayer* identity = inputTensor == nullptr ? nullptr : network->addIdentity(*inputTensor);
        nvinfer1::ITensor* outputTensor = identity == nullptr ? nullptr : identity->getOutput(0);
        if (outputTensor == nullptr)
        {
            return failure(-23, GLYPHSHELL_RUNTIME_ERROR_NATIVE_FAILURE,
                "TensorRT canary identity network construction failed.");
        }
        outputTensor->setName("output");
        network->markOutput(*outputTensor);
        config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 16ULL * 1024ULL * 1024ULL);

        std::unique_ptr<nvinfer1::IHostMemory, TensorRtDelete<nvinfer1::IHostMemory>> plan(
            builder->buildSerializedNetwork(*network, *config));
        if (!plan)
        {
            return failure(-24, GLYPHSHELL_RUNTIME_ERROR_NATIVE_FAILURE,
                logger.lastError().empty() ? "TensorRT canary engine build returned null." : logger.lastError());
        }
        std::unique_ptr<nvinfer1::IRuntime, TensorRtDelete<nvinfer1::IRuntime>> runtime(
            nvinfer1::createInferRuntime(logger));
        std::unique_ptr<nvinfer1::ICudaEngine, TensorRtDelete<nvinfer1::ICudaEngine>> engine(
            runtime == nullptr ? nullptr : runtime->deserializeCudaEngine(plan->data(), plan->size()));
        std::unique_ptr<nvinfer1::IExecutionContext, TensorRtDelete<nvinfer1::IExecutionContext>> context(
            engine == nullptr ? nullptr : engine->createExecutionContext());
        if (!runtime || !engine || !context)
        {
            return failure(-25, GLYPHSHELL_RUNTIME_ERROR_NATIVE_FAILURE,
                logger.lastError().empty() ? "TensorRT canary runtime, engine, or context creation returned null." : logger.lastError());
        }

        size_t const byteCount = static_cast<size_t>(element_count) * sizeof(float);
        CudaMemoryOwner deviceInput;
        CudaMemoryOwner deviceOutput;
        CudaStreamOwner stream;
        cudaStatus = cudaMalloc(deviceInput.address(), byteCount);
        if (cudaStatus != cudaSuccess) return cudaFailure("cudaMalloc(input)", cudaStatus);
        cudaStatus = cudaMalloc(deviceOutput.address(), byteCount);
        if (cudaStatus != cudaSuccess) return cudaFailure("cudaMalloc(output)", cudaStatus);
        cudaStatus = cudaStreamCreateWithFlags(stream.address(), cudaStreamNonBlocking);
        if (cudaStatus != cudaSuccess) return cudaFailure("cudaStreamCreateWithFlags", cudaStatus);
        cudaStatus = cudaMemcpyAsync(deviceInput.get(), input, byteCount, cudaMemcpyHostToDevice, stream.get());
        if (cudaStatus != cudaSuccess) return cudaFailure("cudaMemcpyAsync(input)", cudaStatus);

        if (!context->setTensorAddress("input", deviceInput.get())
            || !context->setTensorAddress("output", deviceOutput.get()))
        {
            return failure(-26, GLYPHSHELL_RUNTIME_ERROR_NATIVE_FAILURE,
                "TensorRT canary tensor-address binding failed.");
        }
        if (!context->enqueueV3(stream.get()))
        {
            return failure(-27, GLYPHSHELL_RUNTIME_ERROR_NATIVE_FAILURE,
                logger.lastError().empty() ? "TensorRT canary enqueueV3 failed." : logger.lastError());
        }
        cudaStatus = cudaMemcpyAsync(output, deviceOutput.get(), byteCount, cudaMemcpyDeviceToHost, stream.get());
        if (cudaStatus != cudaSuccess) return cudaFailure("cudaMemcpyAsync(output)", cudaStatus);
        cudaStatus = cudaStreamSynchronize(stream.get());
        if (cudaStatus != cudaSuccess) return cudaFailure("cudaStreamSynchronize", cudaStatus);
        return success();
    }
    catch (std::bad_alloc const&)
    {
        return failure(-28, GLYPHSHELL_RUNTIME_ERROR_OUT_OF_MEMORY,
            "TensorRT identity canary allocation failed.", true);
    }
    catch (std::exception const& exception)
    {
        return failure(-29, GLYPHSHELL_RUNTIME_ERROR_NATIVE_FAILURE, exception.what());
    }
    catch (...)
    {
        return failure(-30, GLYPHSHELL_RUNTIME_ERROR_NATIVE_FAILURE,
            "TensorRT identity canary failed with an unknown native exception.");
    }
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_engine_load(
    int32_t device_id,
    void const* plan,
    uint64_t plan_bytes,
    void** engine)
{
    if (plan == nullptr || plan_bytes == 0 ||
        plan_bytes > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) || engine == nullptr)
    {
        return failure(-40, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT engine load requires non-empty addressable plan bytes and an output handle.");
    }
    *engine = nullptr;

    return protectNative(-41, "TensorRT engine load", [&]() -> glyphshell_runtime_result {
        cudaError_t const cudaStatus = cudaSetDevice(device_id);
        if (cudaStatus != cudaSuccess) return cudaFailure("cudaSetDevice", cudaStatus);

        auto state = std::make_shared<TensorRtEngineState>();
        state->deviceId = device_id;
        if (!initLibNvInferPlugins(&state->logger, ""))
        {
            return failure(-42, GLYPHSHELL_RUNTIME_ERROR_PROVIDER_UNAVAILABLE,
                "TensorRT standard plugin registration failed.", true);
        }
        state->runtime.reset(nvinfer1::createInferRuntime(state->logger));
        if (!state->runtime)
        {
            return failure(-42, GLYPHSHELL_RUNTIME_ERROR_PROVIDER_UNAVAILABLE,
                state->logger.lastError().empty() ? "TensorRT runtime creation returned null." : state->logger.lastError(), true);
        }
        state->engine.reset(state->runtime->deserializeCudaEngine(plan, static_cast<size_t>(plan_bytes)));
        if (!state->engine)
        {
            return failure(-43, GLYPHSHELL_RUNTIME_ERROR_INCOMPATIBLE_IDENTITY,
                state->logger.lastError().empty() ? "TensorRT rejected the serialized engine plan." : state->logger.lastError());
        }

        auto owned = std::make_unique<TensorRtEngineHandle>();
        owned->state = std::move(state);
        *engine = owned.release();
        return success();
    });
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_engine_free(void* engine)
{
    delete static_cast<TensorRtEngineHandle*>(engine);
    return success();
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_engine_get_info(
    void* engine,
    glyphshell_tensorrt_engine_info* info)
{
    if (engine == nullptr || info == nullptr || info->struct_size != sizeof(glyphshell_tensorrt_engine_info))
    {
        return failure(-44, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT engine info requires compatible non-null handles.");
    }
    auto const* handle = static_cast<TensorRtEngineHandle*>(engine);
    glyphshell_tensorrt_engine_info observed{};
    observed.struct_size = sizeof(observed);
    observed.io_tensor_count = handle->state->engine->getNbIOTensors();
    observed.optimization_profile_count = handle->state->engine->getNbOptimizationProfiles();
    observed.device_id = handle->state->deviceId;
    auto const deviceMemory = handle->state->engine->getDeviceMemorySizeV2();
    observed.device_memory_bytes = deviceMemory < 0 ? 0U : static_cast<uint64_t>(deviceMemory);
    *info = observed;
    return success();
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_engine_get_tensor_info(
    void* engine,
    int32_t tensor_index,
    int32_t profile_index,
    int32_t profile_selector,
    glyphshell_tensorrt_tensor_info* info)
{
    if (engine == nullptr || info == nullptr || info->struct_size != sizeof(glyphshell_tensorrt_tensor_info))
    {
        return failure(-45, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT tensor info requires compatible non-null handles.");
    }
    auto const* handle = static_cast<TensorRtEngineHandle*>(engine);
    auto const& nativeEngine = *handle->state->engine;
    if (tensor_index < 0 || tensor_index >= nativeEngine.getNbIOTensors() ||
        profile_index < 0 || profile_index >= nativeEngine.getNbOptimizationProfiles() ||
        profile_selector < 0 || profile_selector > 2)
    {
        return failure(-46, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT tensor, profile, or selector index is out of range.");
    }

    char const* name = nativeEngine.getIOTensorName(tensor_index);
    if (name == nullptr)
    {
        return failure(-47, GLYPHSHELL_RUNTIME_ERROR_CORRUPT_STATE,
            "TensorRT returned no name for an indexed I/O tensor.");
    }
    auto dimensions = nativeEngine.getTensorShape(name);
    if (nativeEngine.getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT)
    {
        auto const selected = static_cast<nvinfer1::OptProfileSelector>(profile_selector);
        auto const profileDimensions = nativeEngine.getProfileShape(name, profile_index, selected);
        if (profileDimensions.nbDims >= 0) dimensions = profileDimensions;
    }
    if (dimensions.nbDims < 0 || dimensions.nbDims > GLYPHSHELL_TENSORRT_MAX_RANK)
    {
        return failure(-48, GLYPHSHELL_RUNTIME_ERROR_NOT_SUPPORTED,
            "TensorRT tensor rank is invalid or exceeds the Glyphshell ABI limit.");
    }

    glyphshell_tensorrt_tensor_info observed{};
    observed.struct_size = sizeof(observed);
    observed.index = tensor_index;
    auto const ioMode = nativeEngine.getTensorIOMode(name);
    observed.io_mode = ioMode == nvinfer1::TensorIOMode::kINPUT
        ? GLYPHSHELL_TENSORRT_TENSOR_IO_INPUT
        : ioMode == nvinfer1::TensorIOMode::kOUTPUT ? GLYPHSHELL_TENSORRT_TENSOR_IO_OUTPUT : GLYPHSHELL_TENSORRT_TENSOR_IO_NONE;
    observed.data_type = static_cast<int32_t>(nativeEngine.getTensorDataType(name));
    observed.rank = dimensions.nbDims;
    writeDimensions(dimensions, observed.dimensions);
    observed.bytes_per_component = nativeEngine.getTensorBytesPerComponent(name, profile_index);
    observed.components_per_element = nativeEngine.getTensorComponentsPerElement(name, profile_index);
    observed.shape_inference_io = nativeEngine.isShapeInferenceIO(name) ? 1U : 0U;
    size_t const nameBytes = std::char_traits<char>::length(name);
    if (nameBytes >= GLYPHSHELL_TENSORRT_MAX_TENSOR_NAME_BYTES)
    {
        return failure(-49, GLYPHSHELL_RUNTIME_ERROR_NOT_SUPPORTED,
            "TensorRT tensor name exceeds the Glyphshell ABI limit.");
    }
    std::memcpy(observed.name_utf8, name, nameBytes);
    *info = observed;
    return success();
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_engine_get_weight_streaming_info(
    void* engine,
    glyphshell_tensorrt_weight_streaming_info* info)
{
    if (engine == nullptr || info == nullptr || info->struct_size != sizeof(glyphshell_tensorrt_weight_streaming_info))
    {
        return failure(-66, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT weight-streaming info requires compatible non-null handles.");
    }
    auto const* handle = static_cast<TensorRtEngineHandle*>(engine);
    auto const& nativeEngine = *handle->state->engine;
    glyphshell_tensorrt_weight_streaming_info observed{};
    observed.struct_size = sizeof(observed);
    observed.streamable_weight_bytes = nativeEngine.getStreamableWeightsSize();
    observed.current_budget_bytes = nativeEngine.getWeightStreamingBudgetV2();
    observed.automatic_budget_bytes = nativeEngine.getWeightStreamingAutomaticBudget();
    observed.scratch_memory_bytes = nativeEngine.getWeightStreamingScratchMemorySize();
    *info = observed;
    return success();
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_engine_set_weight_streaming_budget_v2(
    void* engine,
    int64_t gpu_memory_budget,
    glyphshell_tensorrt_weight_streaming_info* info)
{
    if (engine == nullptr || info == nullptr ||
        info->struct_size != sizeof(glyphshell_tensorrt_weight_streaming_info) || gpu_memory_budget < 0)
    {
        return failure(-67, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT weight-streaming budget requires an engine, compatible output, and non-negative budget.");
    }
    auto* handle = static_cast<TensorRtEngineHandle*>(engine);
    auto& nativeEngine = *handle->state->engine;
    if (nativeEngine.getStreamableWeightsSize() <= 0)
    {
        return failure(-68, GLYPHSHELL_RUNTIME_ERROR_NOT_SUPPORTED,
            "TensorRT engine was not built with weight streaming enabled.");
    }
    if (!nativeEngine.setWeightStreamingBudgetV2(gpu_memory_budget))
    {
        return failure(-69, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            handle->state->logger.lastError().empty() ? "TensorRT rejected the weight-streaming budget." : handle->state->logger.lastError());
    }
    glyphshell_tensorrt_weight_streaming_info observed{};
    observed.struct_size = sizeof(observed);
    observed.streamable_weight_bytes = nativeEngine.getStreamableWeightsSize();
    observed.current_budget_bytes = nativeEngine.getWeightStreamingBudgetV2();
    observed.automatic_budget_bytes = nativeEngine.getWeightStreamingAutomaticBudget();
    observed.scratch_memory_bytes = nativeEngine.getWeightStreamingScratchMemorySize();
    *info = observed;
    return success();
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_context_create(void* engine, void** context)
{
    if (engine == nullptr || context == nullptr)
    {
        return failure(-50, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT context creation requires an engine and output handle.");
    }
    *context = nullptr;
    return protectNative(-51, "TensorRT context creation", [&]() -> glyphshell_runtime_result {
        auto const* engineHandle = static_cast<TensorRtEngineHandle*>(engine);
        auto owned = std::make_unique<TensorRtContextHandle>();
        owned->state = engineHandle->state;
        owned->context.reset(owned->state->engine->createExecutionContext());
        if (!owned->context)
        {
            return failure(-52, GLYPHSHELL_RUNTIME_ERROR_NATIVE_FAILURE,
                owned->state->logger.lastError().empty() ? "TensorRT context creation returned null." : owned->state->logger.lastError());
        }
        *context = owned.release();
        return success();
    });
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_context_free(void* context)
{
    delete static_cast<TensorRtContextHandle*>(context);
    return success();
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_context_set_optimization_profile(
    void* context,
    int32_t profile_index,
    void* cuda_stream)
{
    if (context == nullptr || cuda_stream == nullptr)
    {
        return failure(-53, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT profile selection requires a context and non-default CUDA stream.");
    }
    auto* handle = static_cast<TensorRtContextHandle*>(context);
    if (!handle->context->setOptimizationProfileAsync(profile_index, static_cast<cudaStream_t>(cuda_stream)))
    {
        return failure(-54, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            handle->state->logger.lastError().empty() ? "TensorRT rejected the optimization profile." : handle->state->logger.lastError());
    }
    return success();
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_context_set_input_shape(
    void* context,
    uint8_t const* tensor_name_utf8,
    int64_t const* dimensions,
    int32_t rank)
{
    if (context == nullptr || tensor_name_utf8 == nullptr || dimensions == nullptr ||
        rank <= 0 || rank > GLYPHSHELL_TENSORRT_MAX_RANK)
    {
        return failure(-55, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT input shape requires a context, name, and rank 1..8 dimensions.");
    }
    auto* handle = static_cast<TensorRtContextHandle*>(context);
    if (!handle->context->setInputShape(tensorName(tensor_name_utf8), readDimensions(dimensions, rank)))
    {
        return failure(-56, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            handle->state->logger.lastError().empty() ? "TensorRT rejected the input shape." : handle->state->logger.lastError());
    }
    return success();
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_context_get_tensor_shape(
    void* context,
    uint8_t const* tensor_name_utf8,
    int64_t* dimensions,
    int32_t capacity,
    int32_t* required_rank)
{
    if (context == nullptr || tensor_name_utf8 == nullptr || required_rank == nullptr || capacity < 0)
    {
        return failure(-57, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT tensor-shape query received an invalid argument.");
    }
    auto* handle = static_cast<TensorRtContextHandle*>(context);
    auto const observed = handle->context->getTensorShape(tensorName(tensor_name_utf8));
    if (observed.nbDims < 0 || observed.nbDims > GLYPHSHELL_TENSORRT_MAX_RANK)
    {
        return failure(-58, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT tensor name is unknown or its rank exceeds the Glyphshell ABI limit.");
    }
    *required_rank = observed.nbDims;
    if (capacity < observed.nbDims || (observed.nbDims > 0 && dimensions == nullptr))
    {
        return failure(-59, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT tensor-shape destination capacity is insufficient.");
    }
    writeDimensions(observed, dimensions);
    return success();
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_context_set_tensor_address(
    void* context,
    uint8_t const* tensor_name_utf8,
    void* device_address)
{
    if (context == nullptr || tensor_name_utf8 == nullptr || device_address == nullptr)
    {
        return failure(-60, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT tensor binding requires a context, name, and device address.");
    }
    auto* handle = static_cast<TensorRtContextHandle*>(context);
    if (!handle->context->setTensorAddress(tensorName(tensor_name_utf8), device_address))
    {
        return failure(-61, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            handle->state->logger.lastError().empty() ? "TensorRT rejected the tensor address." : handle->state->logger.lastError());
    }
    return success();
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_context_validate_shapes(
    void* context,
    int32_t* unspecified_tensor_count)
{
    if (context == nullptr || unspecified_tensor_count == nullptr)
    {
        return failure(-62, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT shape validation requires a context and output count.");
    }
    auto* handle = static_cast<TensorRtContextHandle*>(context);
    int32_t const missing = handle->context->inferShapes(0, nullptr);
    if (missing < 0)
    {
        return failure(-63, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            handle->state->logger.lastError().empty() ? "TensorRT shape inference failed." : handle->state->logger.lastError());
    }
    *unspecified_tensor_count = missing;
    return success();
}

GLYPHSHELL_EXPORT glyphshell_runtime_result glyphshell_tensorrt_context_enqueue(
    void* context,
    void* cuda_stream)
{
    if (context == nullptr || cuda_stream == nullptr)
    {
        return failure(-64, GLYPHSHELL_RUNTIME_ERROR_INVALID_ARGUMENT,
            "TensorRT enqueue requires a context and non-default CUDA stream.");
    }
    auto* handle = static_cast<TensorRtContextHandle*>(context);
    if (!handle->context->enqueueV3(static_cast<cudaStream_t>(cuda_stream)))
    {
        return failure(-65, GLYPHSHELL_RUNTIME_ERROR_NATIVE_FAILURE,
            handle->state->logger.lastError().empty() ? "TensorRT enqueueV3 failed." : handle->state->logger.lastError());
    }
    return success();
}

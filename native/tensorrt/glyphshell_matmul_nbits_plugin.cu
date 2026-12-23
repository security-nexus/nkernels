#include "glyphshell_matmul_nbits_kernel.cuh"

#include <NvInferPlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstring>
#include <new>
#include <string>

namespace
{
constexpr char const* kPluginName{"GlyphshellMatMulNBits"};
constexpr char const* kPluginVersion{"1"};
constexpr int32_t kBlockSize{glyphshell::tensorrt::detail::kMatMulBlockSize};

int64_t volume(nvinfer1::Dims const& dims, int32_t begin, int32_t end) noexcept
{
    int64_t result = 1;
    for (int32_t index = begin; index < end; ++index)
    {
        if (dims.d[index] <= 0)
        {
            return -1;
        }
        result *= dims.d[index];
    }
    return result;
}

class GlyphshellMatMulNBitsPlugin final : public nvinfer1::IPluginV2DynamicExt
{
public:
    GlyphshellMatMulNBitsPlugin() = default;
    GlyphshellMatMulNBitsPlugin(void const*, size_t) noexcept {}

    int32_t getNbOutputs() const noexcept override { return 1; }

    nvinfer1::DimsExprs getOutputDimensions(
        int32_t outputIndex,
        nvinfer1::DimsExprs const* inputs,
        int32_t inputCount,
        nvinfer1::IExprBuilder&) noexcept override
    {
        if (outputIndex != 0 || inputs == nullptr || inputCount != 3 || inputs[0].nbDims < 1 || inputs[1].nbDims < 1)
        {
            return {};
        }
        nvinfer1::DimsExprs output = inputs[0];
        output.d[output.nbDims - 1] = inputs[1].d[0];
        return output;
    }

    int32_t initialize() noexcept override { return 0; }
    void terminate() noexcept override {}

    size_t getWorkspaceSize(
        nvinfer1::PluginTensorDesc const*, int32_t,
        nvinfer1::PluginTensorDesc const*, int32_t) const noexcept override
    {
        return 0;
    }

    int32_t enqueue(
        nvinfer1::PluginTensorDesc const* inputDesc,
        nvinfer1::PluginTensorDesc const*,
        void const* const* inputs,
        void* const* outputs,
        void*,
        cudaStream_t stream) noexcept override
    {
        if (inputDesc == nullptr || inputs == nullptr || outputs == nullptr || inputDesc[0].dims.nbDims < 1)
        {
            return static_cast<int32_t>(cudaErrorInvalidValue);
        }
        nvinfer1::Dims const& activationDims = inputDesc[0].dims;
        nvinfer1::Dims const& weightDims = inputDesc[1].dims;
        nvinfer1::Dims const& scaleDims = inputDesc[2].dims;
        if (weightDims.nbDims != 2 || scaleDims.nbDims != 2)
        {
            return static_cast<int32_t>(cudaErrorInvalidValue);
        }
        int32_t const columns = activationDims.d[activationDims.nbDims - 1];
        int32_t const rows = weightDims.d[0];
        int64_t const tokens = volume(activationDims, 0, activationDims.nbDims - 1);
        if (tokens <= 0 || tokens > INT32_MAX || rows <= 0 || columns <= 0 || columns % kBlockSize != 0
            || weightDims.d[1] != columns || scaleDims.d[0] != rows || scaleDims.d[1] != columns / kBlockSize)
        {
            return static_cast<int32_t>(cudaErrorInvalidValue);
        }
        return static_cast<int32_t>(glyphshell::tensorrt::detail::launchMatMulNBits(
            static_cast<__half const*>(inputs[0]),
            static_cast<uint8_t const*>(inputs[1]),
            static_cast<__half const*>(inputs[2]),
            static_cast<__half*>(outputs[0]),
            static_cast<int32_t>(tokens), rows, columns, stream));
    }

    size_t getSerializationSize() const noexcept override { return 0; }
    void serialize(void*) const noexcept override {}

    bool supportsFormatCombination(
        int32_t position,
        nvinfer1::PluginTensorDesc const* inOut,
        int32_t inputCount,
        int32_t outputCount) noexcept override
    {
        if (inOut == nullptr || inputCount != 3 || outputCount != 1 || position < 0 || position >= 4)
        {
            return false;
        }
        if (inOut[position].format != nvinfer1::PluginFormat::kLINEAR)
        {
            return false;
        }
        switch (position)
        {
        case 0: return inOut[0].type == nvinfer1::DataType::kHALF;
        case 1: return inOut[1].type == nvinfer1::DataType::kINT4;
        case 2: return inOut[2].type == nvinfer1::DataType::kHALF;
        case 3: return inOut[3].type == nvinfer1::DataType::kHALF;
        default: return false;
        }
    }

    char const* getPluginType() const noexcept override { return kPluginName; }
    char const* getPluginVersion() const noexcept override { return kPluginVersion; }

    nvinfer1::IPluginV2DynamicExt* clone() const noexcept override
    {
        auto* plugin = new (std::nothrow) GlyphshellMatMulNBitsPlugin();
        if (plugin != nullptr)
        {
            plugin->setPluginNamespace(mNamespace.c_str());
        }
        return plugin;
    }

    void destroy() noexcept override { delete this; }

    nvinfer1::DataType getOutputDataType(
        int32_t outputIndex,
        nvinfer1::DataType const* inputTypes,
        int32_t inputCount) const noexcept override
    {
        return outputIndex == 0 && inputTypes != nullptr && inputCount == 3
            ? inputTypes[0]
            : nvinfer1::DataType::kHALF;
    }

    void attachToContext(cudnnContext*, cublasContext*, nvinfer1::IGpuAllocator*) noexcept override {}
    void detachFromContext() noexcept override {}

    void setPluginNamespace(char const* pluginNamespace) noexcept override
    {
        mNamespace = pluginNamespace == nullptr ? "" : pluginNamespace;
    }

    char const* getPluginNamespace() const noexcept override { return mNamespace.c_str(); }

    void configurePlugin(
        nvinfer1::DynamicPluginTensorDesc const*, int32_t,
        nvinfer1::DynamicPluginTensorDesc const*, int32_t) noexcept override
    {
    }

private:
    std::string mNamespace;
};

class GlyphshellMatMulNBitsPluginCreator final : public nvinfer1::IPluginCreator
{
public:
    GlyphshellMatMulNBitsPluginCreator() noexcept
    {
        mFields.nbFields = 0;
        mFields.fields = nullptr;
    }

    char const* getPluginName() const noexcept override { return kPluginName; }
    char const* getPluginVersion() const noexcept override { return kPluginVersion; }
    nvinfer1::PluginFieldCollection const* getFieldNames() noexcept override { return &mFields; }

    nvinfer1::IPluginV2* createPlugin(char const*, nvinfer1::PluginFieldCollection const*) noexcept override
    {
        auto* plugin = new (std::nothrow) GlyphshellMatMulNBitsPlugin();
        if (plugin != nullptr)
        {
            plugin->setPluginNamespace(mNamespace.c_str());
        }
        return plugin;
    }

    nvinfer1::IPluginV2* deserializePlugin(char const*, void const* data, size_t length) noexcept override
    {
        if (length != 0)
        {
            return nullptr;
        }
        auto* plugin = new (std::nothrow) GlyphshellMatMulNBitsPlugin(data, length);
        if (plugin != nullptr)
        {
            plugin->setPluginNamespace(mNamespace.c_str());
        }
        return plugin;
    }

    void setPluginNamespace(char const* pluginNamespace) noexcept override
    {
        mNamespace = pluginNamespace == nullptr ? "" : pluginNamespace;
    }

    char const* getPluginNamespace() const noexcept override { return mNamespace.c_str(); }

private:
    nvinfer1::PluginFieldCollection mFields{};
    std::string mNamespace;
};
} // namespace

REGISTER_TENSORRT_PLUGIN(GlyphshellMatMulNBitsPluginCreator);

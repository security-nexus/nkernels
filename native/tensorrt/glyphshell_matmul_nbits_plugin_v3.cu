#include "glyphshell_matmul_nbits_kernel.cuh"

#include <NvInferPlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <new>
#include <string>

namespace
{
constexpr char const* kPluginName{"GlyphshellMatMulNBitsV3"};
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

class GlyphshellMatMulNBitsPluginV3 final : public nvinfer1::IPluginV3,
                                             public nvinfer1::IPluginV3OneCore,
                                             public nvinfer1::IPluginV3OneBuild,
                                             public nvinfer1::IPluginV3OneRuntime
{
public:
    explicit GlyphshellMatMulNBitsPluginV3(std::string pluginNamespace = {})
        : mNamespace(std::move(pluginNamespace))
    {
        mFields.nbFields = 0;
        mFields.fields = nullptr;
    }

    nvinfer1::IPluginCapability* getCapabilityInterface(nvinfer1::PluginCapabilityType type) noexcept override
    {
        switch (type)
        {
        case nvinfer1::PluginCapabilityType::kCORE:
            return static_cast<nvinfer1::IPluginV3OneCore*>(this);
        case nvinfer1::PluginCapabilityType::kBUILD:
            return static_cast<nvinfer1::IPluginV3OneBuild*>(this);
        case nvinfer1::PluginCapabilityType::kRUNTIME:
            return static_cast<nvinfer1::IPluginV3OneRuntime*>(this);
        default:
            return nullptr;
        }
    }

    nvinfer1::IPluginV3* clone() noexcept override
    {
        return new (std::nothrow) GlyphshellMatMulNBitsPluginV3(mNamespace);
    }

    char const* getPluginName() const noexcept override { return kPluginName; }
    char const* getPluginVersion() const noexcept override { return kPluginVersion; }
    char const* getPluginNamespace() const noexcept override { return mNamespace.c_str(); }

    int32_t getNbOutputs() const noexcept override { return 1; }

    int32_t getOutputShapes(
        nvinfer1::DimsExprs const* inputs,
        int32_t inputCount,
        nvinfer1::DimsExprs const*,
        int32_t shapeInputCount,
        nvinfer1::DimsExprs* outputs,
        int32_t outputCount,
        nvinfer1::IExprBuilder&) noexcept override
    {
        if (inputs == nullptr || outputs == nullptr || inputCount != 3 || shapeInputCount != 0 || outputCount != 1
            || inputs[0].nbDims < 1 || inputs[1].nbDims != 2)
        {
            return -1;
        }
        outputs[0] = inputs[0];
        outputs[0].d[outputs[0].nbDims - 1] = inputs[1].d[0];
        return 0;
    }

    int32_t configurePlugin(
        nvinfer1::DynamicPluginTensorDesc const* inputs,
        int32_t inputCount,
        nvinfer1::DynamicPluginTensorDesc const* outputs,
        int32_t outputCount) noexcept override
    {
        return inputs != nullptr && outputs != nullptr && inputCount == 3 && outputCount == 1 ? 0 : -1;
    }

    int32_t getOutputDataTypes(
        nvinfer1::DataType* outputTypes,
        int32_t outputCount,
        nvinfer1::DataType const* inputTypes,
        int32_t inputCount) const noexcept override
    {
        if (outputTypes == nullptr || inputTypes == nullptr || outputCount != 1 || inputCount != 3)
        {
            return -1;
        }
        outputTypes[0] = inputTypes[0];
        return 0;
    }

    bool supportsFormatCombination(
        int32_t position,
        nvinfer1::DynamicPluginTensorDesc const* inOut,
        int32_t inputCount,
        int32_t outputCount) noexcept override
    {
        if (inOut == nullptr || inputCount != 3 || outputCount != 1 || position < 0 || position >= 4
            || inOut[position].desc.format != nvinfer1::PluginFormat::kLINEAR)
        {
            return false;
        }
        switch (position)
        {
        case 0: return inOut[0].desc.type == nvinfer1::DataType::kHALF;
        case 1: return inOut[1].desc.type == nvinfer1::DataType::kINT4;
        case 2: return inOut[2].desc.type == nvinfer1::DataType::kHALF;
        case 3: return inOut[3].desc.type == nvinfer1::DataType::kHALF;
        default: return false;
        }
    }

    size_t getWorkspaceSize(
        nvinfer1::DynamicPluginTensorDesc const*,
        int32_t,
        nvinfer1::DynamicPluginTensorDesc const*,
        int32_t) const noexcept override
    {
        return 0;
    }

    int32_t onShapeChange(
        nvinfer1::PluginTensorDesc const* inputs,
        int32_t inputCount,
        nvinfer1::PluginTensorDesc const* outputs,
        int32_t outputCount) noexcept override
    {
        if (inputs == nullptr || outputs == nullptr || inputCount != 3 || outputCount != 1 || inputs[0].dims.nbDims < 1
            || inputs[1].dims.nbDims != 2 || inputs[2].dims.nbDims != 2)
        {
            return -1;
        }
        int64_t const columns = inputs[0].dims.d[inputs[0].dims.nbDims - 1];
        int64_t const rows = inputs[1].dims.d[0];
        return rows > 0 && rows <= INT32_MAX && columns > 0 && columns <= INT32_MAX
                && columns % kBlockSize == 0 && inputs[1].dims.d[1] == columns
                && inputs[2].dims.d[0] == rows && inputs[2].dims.d[1] == columns / kBlockSize
            ? 0
            : -1;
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
        int64_t const columnsValue = activationDims.d[activationDims.nbDims - 1];
        int64_t const rowsValue = weightDims.d[0];
        int64_t const tokens = volume(activationDims, 0, activationDims.nbDims - 1);
        if (tokens <= 0 || tokens > INT32_MAX || rowsValue <= 0 || rowsValue > INT32_MAX
            || columnsValue <= 0 || columnsValue > INT32_MAX || columnsValue % kBlockSize != 0
            || weightDims.nbDims != 2 || weightDims.d[1] != columnsValue || scaleDims.nbDims != 2
            || scaleDims.d[0] != rowsValue || scaleDims.d[1] != columnsValue / kBlockSize)
        {
            return static_cast<int32_t>(cudaErrorInvalidValue);
        }
        int32_t const rows = static_cast<int32_t>(rowsValue);
        int32_t const columns = static_cast<int32_t>(columnsValue);
        return static_cast<int32_t>(glyphshell::tensorrt::detail::launchMatMulNBits(
            static_cast<__half const*>(inputs[0]),
            static_cast<uint8_t const*>(inputs[1]),
            static_cast<__half const*>(inputs[2]),
            static_cast<__half*>(outputs[0]),
            static_cast<int32_t>(tokens), rows, columns, stream));
    }

    nvinfer1::IPluginV3* attachToContext(nvinfer1::IPluginResourceContext*) noexcept override { return clone(); }

    nvinfer1::PluginFieldCollection const* getFieldsToSerialize() noexcept override { return &mFields; }

private:
    std::string mNamespace;
    nvinfer1::PluginFieldCollection mFields{};
};

class GlyphshellMatMulNBitsPluginV3Creator final : public nvinfer1::IPluginCreatorV3One
{
public:
    GlyphshellMatMulNBitsPluginV3Creator() noexcept
    {
        mFields.nbFields = 0;
        mFields.fields = nullptr;
    }

    char const* getPluginName() const noexcept override { return kPluginName; }
    char const* getPluginVersion() const noexcept override { return kPluginVersion; }
    nvinfer1::PluginFieldCollection const* getFieldNames() noexcept override { return &mFields; }
    nvinfer1::IPluginV3* createPlugin(
        char const*, nvinfer1::PluginFieldCollection const* fields, nvinfer1::TensorRTPhase) noexcept override
    {
        if (fields == nullptr || fields->nbFields != 0)
        {
            return nullptr;
        }
        return new (std::nothrow) GlyphshellMatMulNBitsPluginV3(mNamespace);
    }
    char const* getPluginNamespace() const noexcept override { return mNamespace.c_str(); }

private:
    nvinfer1::PluginFieldCollection mFields{};
    std::string mNamespace;
};
} // namespace

REGISTER_TENSORRT_PLUGIN(GlyphshellMatMulNBitsPluginV3Creator);

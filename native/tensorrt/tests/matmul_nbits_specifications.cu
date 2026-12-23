#include "glyphshell_runtime_abi.h"
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
void require(bool condition, char const* message)
{
    if (!condition) throw std::runtime_error(message);
}
void check(cudaError_t status)
{
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Frozen scalar production baseline, before paired-load consolidation. Keep
// independent of the shared production header so a kernel regression is visible.
__global__ void scalarBaseline(__half const* input, uint8_t const* weights,
    __half const* scales, __half* output, int tokens, int rows, int columns)
{
    int const row = static_cast<int>(blockIdx.x);
    int const token = static_cast<int>(blockIdx.y);
    if (row >= rows || token >= tokens) return;
    size_t const packedOffset = static_cast<size_t>(row) * (columns / 2);
    size_t const scaleOffset = static_cast<size_t>(row) * (columns / 32);
    size_t const inputOffset = static_cast<size_t>(token) * columns;
    float sum = 0.0F;
    for (int column = static_cast<int>(threadIdx.x); column < columns; column += blockDim.x)
    {
        uint8_t const packed = weights[packedOffset + column / 2];
        int const code = (column & 1) == 0 ? packed & 0x0F : packed >> 4;
        float const scale = __half2float(scales[scaleOffset + column / 32]);
        sum = fmaf(static_cast<float>(code - 8) * scale, __half2float(input[inputOffset + column]), sum);
    }
    __shared__ float reduction[256];
    reduction[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1)
    {
        if (static_cast<int>(threadIdx.x) < stride)
            reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) output[static_cast<size_t>(token) * rows + row] = __float2half_rn(reduction[0]);
}

template<typename T> struct DeviceBuffer
{
    T* data{};
    explicit DeviceBuffer(size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(DeviceBuffer const&) = delete;
    DeviceBuffer& operator=(DeviceBuffer const&) = delete;
};
struct Stream
{
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};
struct Event
{
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
};
struct V2Deleter { void operator()(nvinfer1::IPluginV2DynamicExt* p) const { if (p) p->destroy(); } };
struct Plugins
{
    std::unique_ptr<nvinfer1::IPluginV2DynamicExt, V2Deleter> v2;
    std::unique_ptr<nvinfer1::IPluginV3> v3;
    nvinfer1::IPluginV3OneRuntime* runtime{};
    Plugins()
    {
        // This imported call forces the real bridge DLL to load and register its
        // production plugins. No model engine or copied plugin implementation.
        glyphshell_runtime_result_release(nullptr);
        auto* registry = getPluginRegistry();
        auto* c2 = dynamic_cast<nvinfer1::IPluginCreator*>(registry->getCreator("GlyphshellMatMulNBits", "1", ""));
        auto* c3 = dynamic_cast<nvinfer1::IPluginCreatorV3One*>(registry->getCreator("GlyphshellMatMulNBitsV3", "1", ""));
        require(c2 && c3, "Production plugin registration missing");
        nvinfer1::PluginFieldCollection fields{};
        v2.reset(dynamic_cast<nvinfer1::IPluginV2DynamicExt*>(c2->createPlugin("spec-v2", &fields)));
        v3.reset(c3->createPlugin("spec-v3", &fields, nvinfer1::TensorRTPhase::kRUNTIME));
        require(v2 && v3, "Production plugin construction failed");
        require(v2->initialize() == 0, "V2 initialization failed");
        runtime = static_cast<nvinfer1::IPluginV3OneRuntime*>(v3->getCapabilityInterface(nvinfer1::PluginCapabilityType::kRUNTIME));
        require(runtime != nullptr, "V3 runtime capability missing");
    }
    ~Plugins() { if (v2) v2->terminate(); }
};

struct Shape { int rows; int columns; int tokens; int multiplicity; int pattern; };
struct Result
{
    Shape shape;
    size_t compared;
    size_t oracleCount;
    double oracleMaxError;
    std::array<std::vector<float>, 3> samples;
};

uint32_t randomWord(uint32_t& state)
{
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
}

Result exercise(Plugins& plugins, Shape shape, int sampleCount)
{
    int const rows = shape.rows, columns = shape.columns, tokens = shape.tokens;
    size_t const count = static_cast<size_t>(rows) * tokens;
    std::vector<__half> input(static_cast<size_t>(tokens) * columns);
    std::vector<uint8_t> weights(static_cast<size_t>(rows) * columns / 2);
    std::vector<__half> scales(static_cast<size_t>(rows) * columns / 32);
    uint32_t state = 0x8734ab29U ^ static_cast<uint32_t>(rows * 17 + columns + tokens * 31 + shape.pattern);
    for (auto& v : input) v = __float2half_rn(static_cast<float>(static_cast<int>(randomWord(state) % 2049) - 1024) / 1024.0F);
    for (auto& v : weights) v = static_cast<uint8_t>(randomWord(state));
    for (auto& v : scales) v = __float2half_rn(static_cast<float>(1 + randomWord(state) % 32) / 1024.0F);
    if (shape.pattern == 1) std::fill(input.begin(), input.end(), __float2half_rn(0.0F));
    if (shape.pattern == 2) std::fill(weights.begin(), weights.end(), 0x88);
    if (shape.pattern == 3)
    {
        for (size_t i = 0; i < input.size(); ++i) input[i] = __float2half_rn(i % 3 == 0 ? 16.0F : -0.0009765625F);
        for (size_t i = 0; i < weights.size(); ++i) weights[i] = i % 2 == 0 ? 0xf0 : 0x0f;
    }
    DeviceBuffer<__half> dInput(input.size()), dScales(scales.size());
    DeviceBuffer<uint8_t> dWeights(weights.size());
    constexpr size_t guard = 8;
    std::array<std::unique_ptr<DeviceBuffer<__half>>, 3> dOutput;
    for (auto& buffer : dOutput) buffer = std::make_unique<DeviceBuffer<__half>>(count + 2 * guard);
    Stream stream;
    check(cudaMemcpyAsync(dInput.data, input.data(), input.size() * sizeof(__half), cudaMemcpyHostToDevice, stream.value));
    check(cudaMemcpyAsync(dScales.data, scales.data(), scales.size() * sizeof(__half), cudaMemcpyHostToDevice, stream.value));
    check(cudaMemcpyAsync(dWeights.data, weights.data(), weights.size(), cudaMemcpyHostToDevice, stream.value));
    for (auto& buffer : dOutput) check(cudaMemsetAsync(buffer->data, 0x35, (count + 2 * guard) * sizeof(__half), stream.value));
    nvinfer1::PluginTensorDesc desc[3]{};
    desc[0].dims.nbDims = tokens == 1 ? 1 : 3;
    if (tokens == 1) desc[0].dims.d[0] = columns;
    else { desc[0].dims.d[0] = tokens % 4 == 0 ? 4 : 1; desc[0].dims.d[1] = tokens / desc[0].dims.d[0]; desc[0].dims.d[2] = columns; }
    desc[0].type = desc[2].type = nvinfer1::DataType::kHALF;
    desc[1].type = nvinfer1::DataType::kINT4;
    desc[1].dims.nbDims = desc[2].dims.nbDims = 2;
    desc[1].dims.d[0] = desc[2].dims.d[0] = rows;
    desc[1].dims.d[1] = columns;
    desc[2].dims.d[1] = columns / 32;
    for (auto& d : desc) d.format = nvinfer1::TensorFormat::kLINEAR;
    nvinfer1::PluginTensorDesc outputDesc = desc[0];
    outputDesc.dims.d[outputDesc.dims.nbDims - 1] = rows;
    void const* inputs[] = {dInput.data, dWeights.data, dScales.data};
    require(plugins.runtime->onShapeChange(desc, 3, &outputDesc, 1) == 0, "V3 shape admission failed");
    auto launch = [&](int arm)
    {
        void* outputs[] = {dOutput[arm]->data + guard};
        if (arm == 0)
        {
            scalarBaseline<<<dim3(rows, tokens), 256, 0, stream.value>>>(dInput.data, dWeights.data,
                dScales.data, static_cast<__half*>(outputs[0]), tokens, rows, columns);
            check(cudaPeekAtLastError());
        }
        else if (arm == 1) require(plugins.v2->enqueue(desc, &outputDesc, inputs, outputs, nullptr, stream.value) == 0, "V2 enqueue failed");
        else require(plugins.runtime->enqueue(desc, &outputDesc, inputs, outputs, nullptr, stream.value) == 0, "V3 enqueue failed");
    };
    for (int warm = 0; warm < 3; ++warm) for (int arm = 0; arm < 3; ++arm) launch(arm);
    check(cudaStreamSynchronize(stream.value));
    std::array<std::vector<uint16_t>, 3> observed;
    for (int arm = 0; arm < 3; ++arm)
    {
        observed[arm].resize(count + 2 * guard);
        check(cudaMemcpy(observed[arm].data(), dOutput[arm]->data, observed[arm].size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < guard; ++i)
            require(observed[arm][i] == 0x3535 && observed[arm][guard + count + i] == 0x3535, "Output guard overwritten");
        if (arm != 0) require(observed[arm] == observed[0], "Plugin output differs bitwise from scalar baseline");
    }
    Result result{shape, count, std::min(count, size_t{32}), 0.0, {}};
    // Independent double-precision dot product catches a common quantization or
    // layout bug in both CUDA implementations without duplicating their reduction.
    for (size_t sample = 0; sample < result.oracleCount; ++sample)
    {
        size_t const index = result.oracleCount == 1 ? 0 : sample * (count - 1) / (result.oracleCount - 1);
        size_t const row = index % rows, token = index / rows;
        double expected = 0.0, magnitude = 0.0;
        for (int col = 0; col < columns; ++col)
        {
            uint8_t const packed = weights[row * (columns / 2) + col / 2];
            int const code = ((col & 1) == 0 ? packed & 15 : packed >> 4) - 8;
            double const term = code * static_cast<double>(__half2float(scales[row * (columns / 32) + col / 32]))
                * __half2float(input[token * columns + col]);
            expected += term; magnitude += std::abs(term);
        }
        __half_raw raw; raw.x = observed[1][guard + index];
        double const actual = __half2float(__half(raw));
        double const error = std::abs(expected - actual);
        require(std::isfinite(actual) && error <= std::max(0.002, std::abs(expected) * 0.002) + magnitude * 0.000001,
            "Independent double-precision oracle mismatch");
        result.oracleMaxError = std::max(result.oracleMaxError, error);
    }
    Event start, stop;
    constexpr int launchesPerSample = 4;
    for (int sample = 0; sample < sampleCount; ++sample)
        for (int slot = 0; slot < 3; ++slot)
        {
            int const arm = (sample + slot) % 3;
            check(cudaEventRecord(start.value, stream.value));
            for (int repeat = 0; repeat < launchesPerSample; ++repeat) launch(arm);
            check(cudaEventRecord(stop.value, stream.value));
            check(cudaEventSynchronize(stop.value));
            float ms = 0;
            check(cudaEventElapsedTime(&ms, start.value, stop.value));
            result.samples[arm].push_back(ms * 1000.0F / launchesPerSample);
        }
    std::cout << "PASS rows=" << rows << " columns=" << columns << " tokens=" << tokens
        << " pattern=" << shape.pattern << " compared-per-plugin=" << count << std::endl;
    return result;
}

float median(std::vector<float> values)
{
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}
void writeResults(char const* path, std::vector<Result> const& results, cudaDeviceProp const& device)
{
    std::ofstream output(path, std::ios::out | std::ios::trunc);
    require(output.good(), "Cannot write receipt");
    int runtimeVersion = 0, driverVersion = 0;
    check(cudaRuntimeGetVersion(&runtimeVersion)); check(cudaDriverGetVersion(&driverVersion));
    output << std::setprecision(9) << "{\n\"passed\":true,\"scope\":\"production-plugin-enqueue;synthetic-inputs;not-full-model-latency\","
        << "\"device\":\"" << device.name << "\",\"computeMajor\":" << device.major << ",\"computeMinor\":" << device.minor
        << ",\"cudaRuntimeVersion\":" << runtimeVersion << ",\"cudaDriverVersion\":" << driverVersion
        << ",\"tensorRtRuntimeVersion\":" << getInferLibVersion() << ",\"launchesPerTimingSample\":4,\"cases\":[\n";
    double weighted[3]{};
    for (size_t i = 0; i < results.size(); ++i)
    {
        auto const& r = results[i];
        if (i) output << ",\n";
        output << "{\"rows\":" << r.shape.rows << ",\"columns\":" << r.shape.columns << ",\"tokens\":" << r.shape.tokens
            << ",\"pattern\":" << r.shape.pattern << ",\"bitwiseComparedPerPlugin\":" << r.compared
            << ",\"oracleCount\":" << r.oracleCount << ",\"oracleMaxAbsoluteError\":" << r.oracleMaxError << ",\"timings\":[";
        for (int arm = 0; arm < 3; ++arm)
        {
            if (arm) output << ',';
            output << "{\"arm\":\"" << (arm == 0 ? "scalar-baseline" : arm == 1 ? "production-v2" : "production-v3") << "\",\"samplesUs\":[";
            for (size_t s = 0; s < r.samples[arm].size(); ++s) { if (s) output << ','; output << r.samples[arm][s]; }
            output << ']';
            if (!r.samples[arm].empty())
            {
                auto const p50 = median(r.samples[arm]); output << ",\"p50Us\":" << p50;
                if (r.shape.tokens == 1) weighted[arm] += p50 * r.shape.multiplicity;
            }
            output << '}';
        }
        output << "]}";
    }
    output << "\n],\"estimated161ProjectionSumOfP50Us\":{\"scalarBaseline\":" << weighted[0]
        << ",\"productionV2\":" << weighted[1] << ",\"productionV3\":" << weighted[2] << "}}\n";
    require(output.good(), "Receipt write failed");
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
        require(argc == 2, "Usage: glyphshell_matmul_nbits_specifications <new-receipt.json>");
        require(!std::ifstream(argv[1]).good(), "Receipt already exists; choose a new path");
        check(cudaSetDevice(0));
        cudaDeviceProp device{}; check(cudaGetDeviceProperties(&device, 0));
        require(device.major == 8 && device.minor == 6, "This qualification target requires SM86");
        Plugins plugins;
        std::vector<Result> results;
        for (int columns : {32, 64, 96, 224, 256, 288, 512, 544})
            results.push_back(exercise(plugins, {7, columns, 3, 0, 0}, 0));
        for (int pattern : {1, 2, 3}) results.push_back(exercise(plugins, {7, 544, 3, 0, pattern}, 0));
        for (auto shape : {Shape{9216, 3072, 1, 32, 0}, Shape{3072, 3072, 1, 32, 0}, Shape{8192, 3072, 1, 64, 0},
                          Shape{3072, 8192, 1, 32, 0}, Shape{32064, 3072, 1, 1, 0}})
            for (int tokens : {1, 16, 64})
            {
                shape.tokens = tokens;
                results.push_back(exercise(plugins, shape, tokens <= 16 ? 31 : 0));
            }
        writeResults(argv[1], results, device);
        std::cout << "PASS " << results.size() << " cases through each production plugin; receipt=" << argv[1] << std::endl;
        return 0;
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAIL: " << error.what() << std::endl;
        return 1;
    }
}

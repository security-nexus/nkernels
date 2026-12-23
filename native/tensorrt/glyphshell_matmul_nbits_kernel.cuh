#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace glyphshell::tensorrt::detail
{
constexpr int32_t kMatMulBlockSize = 32;
constexpr int32_t kMatMulLogicalLanes = 256;
constexpr int32_t kMatMulThreads = kMatMulLogicalLanes / 2;

// Two adjacent logical lanes share a packed weight byte, scale and half2 load.
// Keep their FP32 accumulators separate and preserve the original 256-lane
// reduction order: combining them early changes model-level numerical results.
static __global__ void matmulNBitsPairedFp16Kernel(
    __half const* input, uint8_t const* packedWeights, __half const* scales,
    __half* output, int32_t tokenCount, int32_t rows, int32_t columns)
{
    int32_t const row = static_cast<int32_t>(blockIdx.x);
    int32_t const token = static_cast<int32_t>(blockIdx.y);
    if (row >= rows || token >= tokenCount)
        return;

    size_t const packedRowOffset = static_cast<size_t>(row) * static_cast<size_t>(columns / 2);
    size_t const scaleRowOffset = static_cast<size_t>(row) * static_cast<size_t>(columns / kMatMulBlockSize);
    size_t const inputOffset = static_cast<size_t>(token) * static_cast<size_t>(columns);
    __half2 const* const activationPairs = reinterpret_cast<__half2 const*>(input + inputOffset);
    float lowSum = 0.0F;
    float highSum = 0.0F;
    for (int32_t pair = static_cast<int32_t>(threadIdx.x); pair < columns / 2; pair += blockDim.x)
    {
        uint8_t const packed = packedWeights[packedRowOffset + static_cast<size_t>(pair)];
        float const scale = __half2float(scales[scaleRowOffset + static_cast<size_t>(pair / (kMatMulBlockSize / 2))]);
        float2 const activation = __half22float2(activationPairs[pair]);
        lowSum = fmaf(static_cast<float>((packed & 0x0F) - 8) * scale, activation.x, lowSum);
        highSum = fmaf(static_cast<float>((packed >> 4) - 8) * scale, activation.y, highSum);
    }

    __shared__ float reduction[kMatMulLogicalLanes];
    int32_t const lowLane = static_cast<int32_t>(threadIdx.x) * 2;
    reduction[lowLane] = lowSum;
    reduction[lowLane + 1] = highSum;
    __syncthreads();
    for (int32_t stride = kMatMulLogicalLanes / 2; stride > 0; stride >>= 1)
    {
        if (static_cast<int32_t>(threadIdx.x) < stride)
            reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        output[static_cast<size_t>(token) * static_cast<size_t>(rows) + static_cast<size_t>(row)]
            = __float2half_rn(reduction[0]);
}

// Plugin callers validate positive dimensions, groups of 32 and linear HALF
// storage. TensorRT device tensors satisfy the half2 alignment requirement.
static cudaError_t launchMatMulNBits(
    __half const* input, uint8_t const* packedWeights, __half const* scales,
    __half* output, int32_t tokenCount, int32_t rows, int32_t columns, cudaStream_t stream)
{
    dim3 const grid(static_cast<uint32_t>(rows), static_cast<uint32_t>(tokenCount));
    matmulNBitsPairedFp16Kernel<<<grid, kMatMulThreads, 0, stream>>>(
        input, packedWeights, scales, output, tokenCount, rows, columns);
    return cudaPeekAtLastError();
}
} // namespace glyphshell::tensorrt::detail

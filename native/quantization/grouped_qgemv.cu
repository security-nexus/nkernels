#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stddef.h>
#include <new>
#include <string.h>
#include <float.h>
#include <limits.h>
#include "glyphshell_exact_layer_math.h"

#if defined(_WIN32)
#define GLYPHSHELL_EXPORT extern "C" __declspec(dllexport)
#else
#define GLYPHSHELL_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace
{
constexpr int Threads = 256;
constexpr int BatchGroupLanes = 8;
constexpr int BatchThreads = 8 * BatchGroupLanes;
constexpr int BatchTokenTile = 16;
constexpr int MaximumBatchTokens = 256;
constexpr int BatchReductionSlots = 8;
constexpr int BatchReductionSplits = 2;

__device__ __forceinline__ float load_scale(const uint8_t* source)
{
    const uint16_t bits = static_cast<uint16_t>(source[0]) |
        static_cast<uint16_t>(static_cast<uint16_t>(source[1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

template <int Bits>
__device__ __forceinline__ int load_code(const uint8_t* packed, int index)
{
    const int bit_offset = index * Bits;
    const int byte_offset = bit_offset >> 3;
    const int shift = bit_offset & 7;
    int value = static_cast<int>(packed[byte_offset]) >> shift;
    if (shift + Bits > 8)
        value |= static_cast<int>(packed[byte_offset + 1]) << (8 - shift);
    return value & ((1 << Bits) - 1);
}

__device__ __forceinline__ int load_code(const uint8_t* packed, int index, int bits)
{
    const int bit_offset = index * bits;
    const int byte_offset = bit_offset >> 3;
    const int shift = bit_offset & 7;
    int value = static_cast<int>(packed[byte_offset]) >> shift;
    if (shift + bits > 8)
        value |= static_cast<int>(packed[byte_offset + 1]) << (8 - shift);
    return value & ((1 << bits) - 1);
}

__device__ __forceinline__ float warp_sum(float value)
{
    constexpr unsigned int mask = 0xffffffffu;
    value += __shfl_down_sync(mask, value, 16);
    value += __shfl_down_sync(mask, value, 8);
    value += __shfl_down_sync(mask, value, 4);
    value += __shfl_down_sync(mask, value, 2);
    value += __shfl_down_sync(mask, value, 1);
    return value;
}

template <bool BFloat16Output>
__global__ void grouped_qgemv_kernel(
    const uint8_t* weights,
    const uint16_t* input,
    void* output,
    int rows,
    int columns,
    int bits,
    int group_size,
    size_t row_bytes)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int quantization_maximum = bits == 4 ? 7 : 15;
    const size_t full_group_bytes = 2 +
        (static_cast<size_t>(group_size) * static_cast<size_t>(bits) + 7) / 8;
    float sum = 0.0f;
    for (int column = threadIdx.x; column < columns; column += blockDim.x)
    {
        const int group = column / group_size;
        const int in_group = column - group * group_size;
        const size_t group_offset = static_cast<size_t>(row) * row_bytes +
            static_cast<size_t>(group) * full_group_bytes;
        const float scale = load_scale(weights + group_offset);
        const int code = load_code(weights + group_offset + 2, in_group, bits);
        const float weight = static_cast<float>(code - quantization_maximum) * scale;
        const float activation = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(input)[column]);
        sum = fmaf(weight, activation, sum);
    }

    __shared__ float reduction[Threads];
    reduction[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = Threads / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
    {
        if constexpr (BFloat16Output)
            reinterpret_cast<__nv_bfloat16*>(output)[row] = __float2bfloat16(reduction[0]);
        else
            reinterpret_cast<float*>(output)[row] = reduction[0];
    }
}

template <int Bits, bool BFloat16Output>
__global__ __launch_bounds__(Threads) void grouped_qgemv_group64_kernel(
    const uint8_t* weights,
    const uint16_t* input,
    void* output,
    int rows,
    int columns,
    size_t row_bytes)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    constexpr int warp_count = Threads / 32;
    constexpr int quantization_maximum = Bits == 4 ? 7 : 15;
    constexpr size_t group_bytes = 2 + (64 * Bits) / 8;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group_count = columns / 64;
    const uint8_t* row_weights = weights + static_cast<size_t>(row) * row_bytes;
    float warp_total = 0.0f;

    // The package ABI uses 64-value groups. Assigning one group to a warp
    // removes per-value division, loads one FP16 scale per 64 weights, and
    // consumes both packed codes and BF16 activations as adjacent pairs.
    for (int group = warp; group < group_count; group += warp_count)
    {
        const uint8_t* group_weights = row_weights + static_cast<size_t>(group) * group_bytes;
        float scale = lane == 0 ? load_scale(group_weights) : 0.0f;
        scale = __shfl_sync(0xffffffffu, scale, 0);
        int code0;
        int code1;
        if constexpr (Bits == 4)
        {
            const uint8_t packed = group_weights[2 + lane];
            code0 = packed & 0x0f;
            code1 = packed >> 4;
        }
        else
        {
            code0 = load_code<Bits>(group_weights + 2, lane * 2);
            code1 = load_code<Bits>(group_weights + 2, lane * 2 + 1);
        }
        const int column = group * 64 + lane * 2;
        const __nv_bfloat162 pair = reinterpret_cast<const __nv_bfloat162*>(input)[column / 2];
        const float2 activation = __bfloat1622float2(pair);
        float pair_sum = static_cast<float>(code0 - quantization_maximum) * scale * activation.x;
        pair_sum = fmaf(static_cast<float>(code1 - quantization_maximum) * scale, activation.y, pair_sum);
        pair_sum = warp_sum(pair_sum);
        if (lane == 0) warp_total += pair_sum;
    }

    __shared__ float warp_sums[warp_count];
    if (lane == 0) warp_sums[warp] = warp_total;
    __syncthreads();
    if (warp == 0)
    {
        float sum = lane < warp_count ? warp_sums[lane] : 0.0f;
        sum = warp_sum(sum);
        if (lane == 0)
        {
            if constexpr (BFloat16Output)
                reinterpret_cast<__nv_bfloat16*>(output)[row] = __float2bfloat16(sum);
            else
                reinterpret_cast<float*>(output)[row] = sum;
        }
    }
}

// Keep the single-vector group/warp reduction order while reusing each packed
// pair and scale across sixteen prompt rows. Eight lanes emulate each original
// 32-lane group: the distance-16 and distance-8 sums become local additions.
// Activations/output are token-major; weights retain the embedded FP16-scale,
// group-64 Q4/Q5 ABI. No extra workspace or dequantized weight storage is needed.
template <int Bits, bool BFloat16Output, int TokenTile = BatchTokenTile, int GroupLanes = BatchGroupLanes,
          bool FullTile = false, bool SplitPartials = false>
__global__ __launch_bounds__(8 * GroupLanes) void grouped_qgemm_group64_kernel(
    const uint8_t* weights, const uint16_t* input, void* output,
    int rows, int columns, int token_count, size_t row_bytes)
{
    static_assert(GroupLanes == 8 || GroupLanes == 16 || GroupLanes == 32);
    static_assert(!SplitPartials || (Bits == 4 && GroupLanes == BatchGroupLanes && TokenTile == BatchTokenTile));
    constexpr int group_slots = BatchReductionSlots;
    constexpr int pairs_per_lane = 32 / GroupLanes;
    constexpr int maximum = Bits == 4 ? 7 : 15;
    constexpr size_t group_bytes = 2 + (64 * Bits) / 8;
    const int row = blockIdx.x;
    const int first_token = blockIdx.y * TokenTile;
    const int lane = threadIdx.x % GroupLanes;
    const int local_slot = threadIdx.x / GroupLanes;
    // Each split CTA owns four complete modulo-eight K chains. Group order inside a chain is unchanged.
    const int group_slot = SplitPartials ? BatchReductionSplits * local_slot + static_cast<int>(blockIdx.z) : local_slot;
    const unsigned int group_mask = (0xffffffffu >> (32 - GroupLanes)) <<
        ((threadIdx.x & 31) / GroupLanes * GroupLanes);
    const uint8_t* row_weights = weights + static_cast<size_t>(row) * row_bytes;
    float totals[TokenTile] = {};
    for (int group = group_slot; group < columns / 64; group += group_slots)
    {
        const uint8_t* packed = row_weights + static_cast<size_t>(group) * group_bytes;
        float scale = lane == 0 ? load_scale(packed) : 0.0f;
        scale = __shfl_sync(group_mask, scale, 0, GroupLanes);
        float weight0[pairs_per_lane], weight1[pairs_per_lane];
        #pragma unroll
        for (int pair = 0; pair < pairs_per_lane; pair++)
        {
            const int pair_lane = lane + pair * GroupLanes;
            int code0, code1;
            if constexpr (Bits == 4)
            {
                const uint8_t codes = packed[2 + pair_lane];
                code0 = codes & 0x0f; code1 = codes >> 4;
            }
            else
            {
                code0 = load_code<Bits>(packed + 2, pair_lane * 2);
                code1 = load_code<Bits>(packed + 2, pair_lane * 2 + 1);
            }
            weight0[pair] = static_cast<float>(code0 - maximum) * scale;
            weight1[pair] = static_cast<float>(code1 - maximum) * scale;
        }
        const int column = group * 64 + lane * 2;
        #pragma unroll
        for (int token = 0; token < TokenTile; token++)
        {
            if (FullTile || first_token + token < token_count)
            {
                const size_t index = static_cast<size_t>(first_token + token) * columns + column;
                float pairs[pairs_per_lane];
                #pragma unroll
                for (int pair = 0; pair < pairs_per_lane; pair++)
                {
                    const float2 activation = __bfloat1622float2(
                        reinterpret_cast<const __nv_bfloat162*>(input)[index / 2 + pair * GroupLanes]);
                    pairs[pair] = weight0[pair] * activation.x;
                    pairs[pair] = fmaf(weight1[pair], activation.y, pairs[pair]);
                }
                // Reproduce the high-distance stages of the original 32-lane
                // reduction locally, then shuffle within this smaller group.
                #pragma unroll
                for (int step = pairs_per_lane / 2; step > 0; step >>= 1)
                    #pragma unroll
                    for (int pair = 0; pair < step; pair++) pairs[pair] += pairs[pair + step];
                float sum = pairs[0];
                #pragma unroll
                for (int offset = GroupLanes / 2; offset > 0; offset >>= 1)
                    sum += __shfl_down_sync(group_mask, sum, offset, GroupLanes);
                if (lane == 0) totals[token] += sum;
            }
        }
    }
    if constexpr (SplitPartials)
    {
        if (lane == 0)
        {
            #pragma unroll
            for (int token = 0; token < TokenTile; token++)
            {
                if (FullTile || first_token + token < token_count)
                {
                    const size_t index = static_cast<size_t>(first_token + token) * rows + row;
                    static_cast<float*>(output)[index * group_slots + group_slot] = totals[token];
                }
            }
        }
        return;
    }
    __shared__ float sums[TokenTile][group_slots];
    if (lane == 0)
    {
        #pragma unroll
        for (int token = 0; token < TokenTile; token++) sums[token][group_slot] = totals[token];
    }
    __syncthreads();
    if (threadIdx.x < 32)
    {
        #pragma unroll
        for (int token = 0; token < TokenTile; token++)
        {
            if (FullTile || first_token + token < token_count)
            {
                float sum = threadIdx.x < group_slots ? sums[token][threadIdx.x] : 0.0f;
                sum = warp_sum(sum);
                if (threadIdx.x == 0)
                {
                    const size_t index = static_cast<size_t>(first_token + token) * rows + row;
                    if constexpr (BFloat16Output)
                        reinterpret_cast<__nv_bfloat16*>(output)[index] = __float2bfloat16(sum);
                    else reinterpret_cast<float*>(output)[index] = sum;
                }
            }
        }
    }
}

// A whole warp reproduces the original eight slot lanes, 24 positive zeros and shuffle order.
constexpr int BatchReductionWarps = 8;
template <bool BFloat16Output>
__global__ void grouped_qgemm_split2_reduce(const float* partials, void* output, int rows)
{
    const unsigned row = blockIdx.x * BatchReductionWarps + threadIdx.x / 32;
    if (row >= static_cast<unsigned>(rows)) return;
    const size_t index = static_cast<size_t>(blockIdx.y) * rows + row;
    const unsigned lane = threadIdx.x % 32;
    float sum = lane < BatchReductionSlots ? partials[index * BatchReductionSlots + lane] : 0.0f;
    sum = warp_sum(sum);
    if (lane == 0)
    {
        if constexpr (BFloat16Output)
            static_cast<__nv_bfloat16*>(output)[index] = __float2bfloat16(sum);
        else static_cast<float*>(output)[index] = sum;
    }
}

bool valid_geometry(int rows, int columns, int bits, int group_size)
{
    return rows > 0 && columns > 0 && (bits == 4 || bits == 5) &&
        group_size > 0 && group_size % 32 == 0;
}

size_t row_bytes(int columns, int bits, int group_size)
{
    const int groups = (columns + group_size - 1) / group_size;
    const size_t full_group_bytes = 2 +
        (static_cast<size_t>(group_size) * static_cast<size_t>(bits) + 7) / 8;
    const int last_values = columns - (groups - 1) * group_size;
    const size_t last_group_bytes = 2 +
        (static_cast<size_t>(last_values) * static_cast<size_t>(bits) + 7) / 8;
    return static_cast<size_t>(groups - 1) * full_group_bytes + last_group_bytes;
}

cudaError_t launch(
    const uint8_t* weights,
    const uint16_t* input,
    void* output,
    int rows,
    int columns,
    int bits,
    int group_size,
    int output_precision,
    cudaStream_t stream)
{
    if (!weights || !input || !output || !valid_geometry(rows, columns, bits, group_size) ||
        (output_precision != 0 && output_precision != 1))
        return cudaErrorInvalidValue;
    const size_t stride = row_bytes(columns, bits, group_size);
    if (group_size == 64 && columns % 64 == 0 && bits == 4 && output_precision == 0)
        grouped_qgemm_group64_kernel<4, false, 1><<<rows, BatchThreads, 0, stream>>>(
            weights, input, output, rows, columns, 1, stride);
    else if (group_size == 64 && columns % 64 == 0 && bits == 4)
        grouped_qgemm_group64_kernel<4, true, 1><<<rows, BatchThreads, 0, stream>>>(
            weights, input, output, rows, columns, 1, stride);
    else if (group_size == 64 && columns % 64 == 0 && bits == 5 && output_precision == 0)
        grouped_qgemm_group64_kernel<5, false, 1><<<rows, BatchThreads, 0, stream>>>(
            weights, input, output, rows, columns, 1, stride);
    else if (group_size == 64 && columns % 64 == 0 && bits == 5)
        grouped_qgemm_group64_kernel<5, true, 1><<<rows, BatchThreads, 0, stream>>>(
            weights, input, output, rows, columns, 1, stride);
    else if (output_precision == 0)
        grouped_qgemv_kernel<false><<<rows, Threads, 0, stream>>>(
            weights, input, output, rows, columns, bits, group_size, stride);
    else
        grouped_qgemv_kernel<true><<<rows, Threads, 0, stream>>>(
            weights, input, output, rows, columns, bits, group_size, stride);
    return cudaGetLastError();
}

__global__ void matmul_nbits_fp16_kernel(
    const uint16_t* input,
    const uint8_t* packed_weights,
    const uint16_t* scales,
    uint16_t* output,
    int token_count,
    int rows,
    int columns,
    int block_size)
{
    const int row = blockIdx.x;
    const int token = blockIdx.y;
    if (row >= rows || token >= token_count) return;
    const size_t packed_row_offset = static_cast<size_t>(row) * static_cast<size_t>(columns / 2);
    const size_t scale_row_offset = static_cast<size_t>(row) * static_cast<size_t>(columns / block_size);
    const size_t input_offset = static_cast<size_t>(token) * static_cast<size_t>(columns);
    float sum = 0.0f;
    for (int column = threadIdx.x; column < columns; column += blockDim.x)
    {
        const uint8_t packed = packed_weights[packed_row_offset + static_cast<size_t>(column / 2)];
        const int code = (column & 1) == 0 ? packed & 0x0F : packed >> 4;
        const float scale = __half2float(__ushort_as_half(scales[scale_row_offset + static_cast<size_t>(column / block_size)]));
        const float activation = __half2float(__ushort_as_half(input[input_offset + static_cast<size_t>(column)]));
        sum = fmaf(static_cast<float>(code - 8) * scale, activation, sum);
    }
    __shared__ float reduction[Threads];
    reduction[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = Threads / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        output[static_cast<size_t>(token) * static_cast<size_t>(rows) + static_cast<size_t>(row)] =
            __half_as_ushort(__float2half_rn(reduction[0]));
}

cudaError_t launch_matmul_nbits_fp16(
    const uint16_t* input,
    const uint8_t* packed_weights,
    const uint16_t* scales,
    uint16_t* output,
    int token_count,
    int rows,
    int columns,
    int block_size,
    cudaStream_t stream)
{
    if (!input || !packed_weights || !scales || !output || token_count <= 0 || rows <= 0 ||
        columns <= 0 || block_size != 32 || columns % block_size != 0)
        return cudaErrorInvalidValue;
    const dim3 grid(static_cast<unsigned int>(rows), static_cast<unsigned int>(token_count));
    matmul_nbits_fp16_kernel<<<grid, Threads, 0, stream>>>(
        input, packed_weights, scales, output, token_count, rows, columns, block_size);
    return cudaGetLastError();
}

__device__ __forceinline__ float block_sum(float value, float* reduction)
{
    reduction[threadIdx.x] = value;
    __syncthreads();
    for (int stride = Threads / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
        __syncthreads();
    }
    // Every thread must read the result before any thread reuses the buffer:
    // a following reduction writes reduction[threadIdx.x], including slot 0.
    const float result = reduction[0];
    __syncthreads();
    return result;
}

template <bool BFloat16Output>
__global__ void gated_delta_net_recurrent_kernel(
    const uint16_t* query,
    const uint16_t* key,
    const uint16_t* value,
    const uint16_t* a,
    const uint16_t* b,
    const float* a_log,
    const float* dt_bias,
    float* state,
    void* output,
    int token_count,
    int key_head_count,
    int value_head_count,
    int key_dimension,
    int value_dimension,
    int query_token_stride,
    int key_token_stride,
    int value_token_stride)
{
    const int value_head = blockIdx.x;
    const int value_index = blockIdx.y;
    const int key_index = threadIdx.x;
    if (value_head >= value_head_count || value_index >= value_dimension) return;

    const int value_heads_per_key_head = value_head_count / key_head_count;
    const int key_head = value_head / value_heads_per_key_head;
    const size_t state_offset =
        (static_cast<size_t>(value_head) * value_dimension + value_index) * key_dimension;
    float state_value = key_index < key_dimension ? state[state_offset + key_index] : 0.0f;
    const float inverse_sqrt_dimension = rsqrtf(static_cast<float>(key_dimension));
    __shared__ float reduction[Threads];
    __shared__ float query_norm;
    __shared__ float key_norm;
    __shared__ float decay;
    __shared__ float gate_beta;
    __shared__ float predicted;

    for (int token = 0; token < token_count; ++token)
    {
        const size_t query_offset = static_cast<size_t>(token) * query_token_stride +
            static_cast<size_t>(key_head) * key_dimension;
        const size_t key_offset = static_cast<size_t>(token) * key_token_stride +
            static_cast<size_t>(key_head) * key_dimension;
        const float query_value = key_index < key_dimension
            ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(query)[query_offset + key_index])
            : 0.0f;
        const float key_value = key_index < key_dimension
            ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(key)[key_offset + key_index])
            : 0.0f;
        const float query_squared = block_sum(query_value * query_value, reduction);
        const float key_squared = block_sum(key_value * key_value, reduction);
        if (key_index == 0)
        {
            query_norm = rsqrtf(query_squared + 1e-6f);
            key_norm = rsqrtf(key_squared + 1e-6f);
            const size_t gate_offset = static_cast<size_t>(token) * value_head_count + value_head;
            const float gate_a = __bfloat162float(
                reinterpret_cast<const __nv_bfloat16*>(a)[gate_offset]);
            const float gate_b = __bfloat162float(
                reinterpret_cast<const __nv_bfloat16*>(b)[gate_offset]);
            const float softplus_input = gate_a + dt_bias[value_head];
            const float softplus = softplus_input <= 20.0f
                ? log1pf(expf(softplus_input))
                : softplus_input;
            decay = expf(-expf(a_log[value_head]) * softplus);
            gate_beta = 1.0f / (1.0f + expf(-gate_b));
        }
        __syncthreads();

        state_value *= decay;
        const float normalized_key = key_value * key_norm;
        const float prediction_sum = block_sum(state_value * normalized_key, reduction);
        if (key_index == 0) predicted = prediction_sum;
        __syncthreads();

        const size_t value_input_offset = static_cast<size_t>(token) * value_token_stride +
            static_cast<size_t>(value_head) * value_dimension + value_index;
        const size_t output_offset =
            (static_cast<size_t>(token) * value_head_count + value_head) * value_dimension + value_index;
        const float input_value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(value)[value_input_offset]);
        state_value += (input_value - predicted) * gate_beta * normalized_key;
        const float normalized_query = query_value * query_norm * inverse_sqrt_dimension;
        const float result = block_sum(state_value * normalized_query, reduction);
        if (key_index == 0)
        {
            if constexpr (BFloat16Output)
                reinterpret_cast<__nv_bfloat16*>(output)[output_offset] = __float2bfloat16(result);
            else
                reinterpret_cast<float*>(output)[output_offset] = result;
        }
        __syncthreads();
    }
    if (key_index < key_dimension) state[state_offset + key_index] = state_value;
}

bool valid_gated_delta_net_geometry(
    int token_count,
    int key_head_count,
    int value_head_count,
    int key_dimension,
    int value_dimension,
    int output_precision)
{
    return token_count > 0 && key_head_count > 0 && value_head_count > 0 &&
        value_head_count % key_head_count == 0 && key_dimension > 0 &&
        key_dimension <= Threads && value_dimension > 0 &&
        (output_precision == 0 || output_precision == 1);
}

cudaError_t launch_gated_delta_net_recurrent(
    const uint16_t* query,
    const uint16_t* key,
    const uint16_t* value,
    const uint16_t* a,
    const uint16_t* b,
    const float* a_log,
    const float* dt_bias,
    float* state,
    void* output,
    int token_count,
    int key_head_count,
    int value_head_count,
    int key_dimension,
    int value_dimension,
    int output_precision,
    int query_token_stride,
    int key_token_stride,
    int value_token_stride,
    cudaStream_t stream)
{
    if (!query || !key || !value || !a || !b || !a_log || !dt_bias || !state || !output ||
        !valid_gated_delta_net_geometry(token_count, key_head_count, value_head_count,
            key_dimension, value_dimension, output_precision))
        return cudaErrorInvalidValue;
    const dim3 grid(value_head_count, value_dimension);
    if (output_precision == 0)
        gated_delta_net_recurrent_kernel<false><<<grid, Threads, 0, stream>>>(
            query, key, value, a, b, a_log, dt_bias, state, output, token_count,
            key_head_count, value_head_count, key_dimension, value_dimension,
            query_token_stride, key_token_stride, value_token_stride);
    else
        gated_delta_net_recurrent_kernel<true><<<grid, Threads, 0, stream>>>(
            query, key, value, a, b, a_log, dt_bias, state, output, token_count,
            key_head_count, value_head_count, key_dimension, value_dimension,
            query_token_stride, key_token_stride, value_token_stride);
    return cudaGetLastError();
}

template <bool PreactivationOutput = false>
__global__ void causal_depthwise_conv_silu_kernel(
    const uint16_t* input,
    const uint16_t* weight,
    uint16_t* state,
    void* output,
    int token_count,
    int channel_count,
    int kernel_width)
{
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= channel_count) return;
    const size_t state_offset = static_cast<size_t>(channel) * kernel_width;
    for (int token = 0; token < token_count; ++token)
    {
        for (int index = 0; index < kernel_width - 1; ++index)
            state[state_offset + index] = state[state_offset + index + 1];
        state[state_offset + kernel_width - 1] =
            input[static_cast<size_t>(token) * channel_count + channel];
        float sum = 0.0f;
        for (int index = 0; index < kernel_width; ++index)
        {
            const float state_value = __bfloat162float(
                reinterpret_cast<const __nv_bfloat16*>(state)[state_offset + index]);
            const float weight_value = __bfloat162float(
                reinterpret_cast<const __nv_bfloat16*>(weight)[state_offset + index]);
            sum = fmaf(state_value, weight_value, sum);
        }
        if constexpr (PreactivationOutput)
            static_cast<float*>(output)[static_cast<size_t>(token) * channel_count + channel] = sum;
        else
        {
            const float silu = sum / (1.0f + expf(-sum));
            reinterpret_cast<__nv_bfloat16*>(output)[
                static_cast<size_t>(token) * channel_count + channel] = __float2bfloat16(silu);
        }
    }
}

cudaError_t launch_causal_depthwise_conv_silu(
    const uint16_t* input,
    const uint16_t* weight,
    uint16_t* state,
    uint16_t* output,
    int token_count,
    int channel_count,
    int kernel_width,
    cudaStream_t stream)
{
    if (!input || !weight || !state || !output || token_count <= 0 ||
        channel_count <= 0 || kernel_width < 2 || kernel_width > 8)
        return cudaErrorInvalidValue;
    const int blocks = (channel_count + Threads - 1) / Threads;
    causal_depthwise_conv_silu_kernel<><<<blocks, Threads, 0, stream>>>(
        input, weight, state, output, token_count, channel_count, kernel_width);
    return cudaGetLastError();
}

template <bool ZeroCenteredWeight>
__global__ void rms_norm_bf16_kernel(
    const uint16_t* input,
    const uint16_t* weight,
    uint16_t* output,
    int vector_count,
    int width,
    float epsilon)
{
    const int vector = blockIdx.x;
    if (vector >= vector_count) return;
    const size_t offset = static_cast<size_t>(vector) * width;
    float sum = 0.0f;
    for (int column = threadIdx.x; column < width; column += blockDim.x)
    {
        const float value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(input)[offset + column]);
        sum = fmaf(value, value, sum);
    }
    __shared__ float reduction[Threads];
    const float squared_sum = block_sum(sum, reduction);
    __shared__ float inverse_rms;
    if (threadIdx.x == 0) inverse_rms = rsqrtf(squared_sum / static_cast<float>(width) + epsilon);
    __syncthreads();
    for (int column = threadIdx.x; column < width; column += blockDim.x)
    {
        const float value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(input)[offset + column]);
        const float gamma = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(weight)[column]);
        const float scale = ZeroCenteredWeight ? 1.0f + gamma : gamma;
        reinterpret_cast<__nv_bfloat16*>(output)[offset + column] =
            __float2bfloat16(value * inverse_rms * scale);
    }
}

__global__ void residual_add_bf16_kernel(
    const uint16_t* left,
    const uint16_t* right,
    uint16_t* output,
    int value_count)
{
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
        index < value_count; index += blockDim.x * gridDim.x)
    {
        const float sum = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(left)[index]) +
            __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(right)[index]);
        reinterpret_cast<__nv_bfloat16*>(output)[index] = __float2bfloat16(sum);
    }
}

__global__ void silu_multiply_bf16_kernel(
    const uint16_t* gate,
    const uint16_t* up,
    uint16_t* output,
    int value_count)
{
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
        index < value_count; index += blockDim.x * gridDim.x)
    {
        const float gate_value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(gate)[index]);
        const float up_value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(up)[index]);
        const float silu = gate_value / (1.0f + expf(-gate_value));
        reinterpret_cast<__nv_bfloat16*>(output)[index] = __float2bfloat16(silu * up_value);
    }
}

__global__ void sigmoid_attention_gate_bf16_kernel(
    const uint16_t* query_and_gate,
    const uint16_t* attended,
    uint16_t* output,
    int query_heads,
    int head_dimension)
{
    const int value_count = query_heads * head_dimension;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
        index < value_count; index += blockDim.x * gridDim.x)
    {
        const int head = index / head_dimension;
        const int column = index - head * head_dimension;
        const size_t gate_offset =
            static_cast<size_t>(head) * head_dimension * 2 + head_dimension + column;
        const float gate = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(query_and_gate)[gate_offset]);
        const float value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(attended)[index]);
        reinterpret_cast<__nv_bfloat16*>(output)[index] =
            __float2bfloat16(value / (1.0f + expf(-gate)));
    }
}

template<bool DevicePosition = false>
__global__ void rotary_grouped_query_bf16_kernel(
    const uint16_t* query_gate,
    const uint16_t* norm_weight,
    uint16_t* query_work,
    int position,
    int query_heads,
    int head_dimension,
    int rotary_dimension,
    float rope_theta,
    float epsilon,
    const int* position_address = nullptr,
    int maximum_context_tokens = 0,
    int* request_index = nullptr)
{
    const int head = blockIdx.x;
    if (head >= query_heads) return;
    const size_t source_offset = static_cast<size_t>(head) * head_dimension * 2;
    const size_t output_offset = static_cast<size_t>(head) * head_dimension;
    if constexpr (DevicePosition)
    {
        position = *position_address;
        if (position < 0 || position >= maximum_context_tokens)
        {
            // Explicitly poison the request index; a non-finite query alone is
            // not a reliable status signal in every attention implementation.
            if (head == 0 && threadIdx.x == 0) atomicExch(request_index, -1);
            for (int column = threadIdx.x; column < head_dimension; column += blockDim.x)
                query_work[output_offset + column] = 0x7fc0;
            return;
        }
    }
    float sum = 0.0f;
    for (int column = threadIdx.x; column < head_dimension; column += blockDim.x)
    {
        const float value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(query_gate)[source_offset + column]);
        sum = fmaf(value, value, sum);
    }
    __shared__ float reduction[Threads];
    const float squared_sum = block_sum(sum, reduction);
    __shared__ float inverse_rms;
    if (threadIdx.x == 0) inverse_rms = rsqrtf(squared_sum / head_dimension + epsilon);
    __syncthreads();

    const int half = rotary_dimension / 2;
    for (int index = threadIdx.x; index < half; index += blockDim.x)
    {
        const float left = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(query_gate)[source_offset + index]) *
            inverse_rms * (1.0f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(norm_weight)[index]));
        const float right = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(query_gate)[source_offset + index + half]) *
            inverse_rms * (1.0f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(norm_weight)[index + half]));
        const float angle = static_cast<float>(position) *
            powf(rope_theta, -2.0f * static_cast<float>(index) / static_cast<float>(rotary_dimension));
        float sine;
        float cosine;
        sincosf(angle, &sine, &cosine);
        reinterpret_cast<__nv_bfloat16*>(query_work)[output_offset + index] =
            __float2bfloat16(left * cosine - right * sine);
        reinterpret_cast<__nv_bfloat16*>(query_work)[output_offset + index + half] =
            __float2bfloat16(right * cosine + left * sine);
    }
    for (int column = rotary_dimension + threadIdx.x; column < head_dimension; column += blockDim.x)
    {
        const float value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(query_gate)[source_offset + column]);
        const float gamma = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(norm_weight)[column]);
        reinterpret_cast<__nv_bfloat16*>(query_work)[output_offset + column] =
            __float2bfloat16(value * inverse_rms * (1.0f + gamma));
    }
}

template<bool DevicePosition = false>
__global__ void rotary_grouped_key_bf16_kernel(
    const uint16_t* key,
    const uint16_t* norm_weight,
    uint16_t* key_cache,
    int position,
    int cache_position,
    int key_value_heads,
    int head_dimension,
    int rotary_dimension,
    float rope_theta,
    float epsilon,
    uint16_t* current_key = nullptr,
    const int* position_address = nullptr,
    const int* page_table = nullptr,
    int maximum_context_tokens = 0,
    int physical_page_count = 0,
    int block_tokens = 0,
    int* request_index = nullptr)
{
    const int head = blockIdx.x;
    if (head >= key_value_heads) return;
    const size_t source_offset = static_cast<size_t>(head) * head_dimension;
    if constexpr (DevicePosition)
    {
        position = *position_address;
        const int physical_page = position >= 0 && position < maximum_context_tokens
            ? page_table[position / block_tokens] : -1;
        if (physical_page < 0 || physical_page >= physical_page_count)
        {
            if (head == 0 && threadIdx.x == 0) atomicExch(request_index, -1);
            for (int column = threadIdx.x; column < head_dimension; column += blockDim.x)
                current_key[source_offset + column] = 0x7fc0;
            return;
        }
        cache_position = physical_page * block_tokens + position % block_tokens;
    }
    const size_t cache_offset =
        (static_cast<size_t>(cache_position) * key_value_heads + head) * head_dimension;
    float sum = 0.0f;
    for (int column = threadIdx.x; column < head_dimension; column += blockDim.x)
    {
        const float input_value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(key)[source_offset + column]);
        sum = fmaf(input_value, input_value, sum);
    }
    __shared__ float reduction[Threads];
    const float squared_sum = block_sum(sum, reduction);
    __shared__ float inverse_rms;
    if (threadIdx.x == 0) inverse_rms = rsqrtf(squared_sum / head_dimension + epsilon);
    __syncthreads();

    const int half = rotary_dimension / 2;
    for (int index = threadIdx.x; index < half; index += blockDim.x)
    {
        const float left = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(key)[source_offset + index]) *
            inverse_rms * (1.0f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(norm_weight)[index]));
        const float right = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(key)[source_offset + index + half]) *
            inverse_rms * (1.0f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(norm_weight)[index + half]));
        const float angle = static_cast<float>(position) *
            powf(rope_theta, -2.0f * static_cast<float>(index) / static_cast<float>(rotary_dimension));
        float sine;
        float cosine;
        sincosf(angle, &sine, &cosine);
        reinterpret_cast<__nv_bfloat16*>(key_cache)[cache_offset + index] =
            __float2bfloat16(left * cosine - right * sine);
        reinterpret_cast<__nv_bfloat16*>(key_cache)[cache_offset + index + half] =
            __float2bfloat16(right * cosine + left * sine);
        if constexpr (DevicePosition)
        {
            // All norm reads have crossed the barrier above. Each rotary pair
            // has one writer, so current_key may alias the original key input.
            current_key[source_offset + index] = key_cache[cache_offset + index];
            current_key[source_offset + index + half] = key_cache[cache_offset + index + half];
        }
    }
    for (int column = rotary_dimension + threadIdx.x; column < head_dimension; column += blockDim.x)
    {
        const float input_value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(key)[source_offset + column]);
        const float gamma = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(norm_weight)[column]);
        reinterpret_cast<__nv_bfloat16*>(key_cache)[cache_offset + column] =
            __float2bfloat16(input_value * inverse_rms * (1.0f + gamma));
        if constexpr (DevicePosition)
            current_key[source_offset + column] = key_cache[cache_offset + column];
    }
}

__global__ void append_grouped_value_metadata_bf16_kernel(
    const uint16_t* value, uint16_t* value_cache, const int* position_address,
    const int* page_table, int maximum_context_tokens, int physical_page_count,
    int block_tokens, int values_per_token)
{
    const int position = *position_address;
    if (position < 0 || position >= maximum_context_tokens) return;
    const int page = page_table[position / block_tokens];
    if (page < 0 || page >= physical_page_count) return;
    const size_t cache_offset = static_cast<size_t>(page * block_tokens + position % block_tokens) * values_per_token;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < values_per_token; index += blockDim.x * gridDim.x)
        value_cache[cache_offset + index] = value[index];
}

__global__ void append_grouped_value_bf16_kernel(
    const uint16_t* value,
    uint16_t* value_cache,
    int position,
    int values_per_token)
{
    const size_t cache_offset = static_cast<size_t>(position) * values_per_token;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
        index < values_per_token; index += blockDim.x * gridDim.x)
        value_cache[cache_offset + index] = value[index];
}

__global__ void dense_grouped_query_score_bf16_kernel(
    const uint16_t* query,
    const uint16_t* key_cache,
    float* scores,
    int position,
    int query_heads,
    int key_value_heads,
    int head_dimension,
    int maximum_context_tokens,
    float attention_scale)
{
    const int query_head = blockIdx.x;
    if (query_head >= query_heads) return;
    const int key_value_head = query_head / (query_heads / key_value_heads);
    const size_t query_offset = static_cast<size_t>(query_head) * head_dimension;
    __shared__ float reduction[Threads];
    for (int token = 0; token <= position; token++)
    {
        const size_t key_offset =
            (static_cast<size_t>(token) * key_value_heads + key_value_head) * head_dimension;
        float sum = 0.0f;
        for (int column = threadIdx.x; column < head_dimension; column += blockDim.x)
        {
            const float query_value = __bfloat162float(
                reinterpret_cast<const __nv_bfloat16*>(query)[query_offset + column]);
            const float key_value = __bfloat162float(
                reinterpret_cast<const __nv_bfloat16*>(key_cache)[key_offset + column]);
            sum = fmaf(query_value, key_value, sum);
        }
        const float score = block_sum(sum, reduction);
        if (threadIdx.x == 0)
            scores[static_cast<size_t>(query_head) * maximum_context_tokens + token] =
                score * attention_scale;
        __syncthreads();
    }
}

__device__ __forceinline__ float block_max(float value, float* reduction)
{
    reduction[threadIdx.x] = value;
    __syncthreads();
    for (int stride = Threads / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride) reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + stride]);
        __syncthreads();
    }
    // See block_sum: read the result, then fence before the buffer is reused.
    const float result = reduction[0];
    __syncthreads();
    return result;
}

__global__ void dense_grouped_query_gated_value_bf16_kernel(
    const uint16_t* query_gate,
    const uint16_t* value_cache,
    const float* scores,
    uint16_t* output,
    int position,
    int query_heads,
    int key_value_heads,
    int head_dimension,
    int maximum_context_tokens)
{
    const int query_head = blockIdx.x;
    if (query_head >= query_heads) return;
    const int key_value_head = query_head / (query_heads / key_value_heads);
    const float* head_scores = scores + static_cast<size_t>(query_head) * maximum_context_tokens;
    float local_maximum = -FLT_MAX;
    for (int token = threadIdx.x; token <= position; token += blockDim.x)
        local_maximum = fmaxf(local_maximum, head_scores[token]);
    __shared__ float reduction[Threads];
    const float maximum = block_max(local_maximum, reduction);
    float local_sum = 0.0f;
    for (int token = threadIdx.x; token <= position; token += blockDim.x)
        local_sum += expf(head_scores[token] - maximum);
    const float denominator = block_sum(local_sum, reduction);

    const size_t gate_offset = static_cast<size_t>(query_head) * head_dimension * 2 + head_dimension;
    const size_t output_offset = static_cast<size_t>(query_head) * head_dimension;
    for (int column = threadIdx.x; column < head_dimension; column += blockDim.x)
    {
        float attended = 0.0f;
        for (int token = 0; token <= position; token++)
        {
            const size_t value_offset =
                (static_cast<size_t>(token) * key_value_heads + key_value_head) * head_dimension + column;
            const float value = __bfloat162float(
                reinterpret_cast<const __nv_bfloat16*>(value_cache)[value_offset]);
            attended = fmaf(expf(head_scores[token] - maximum) / denominator, value, attended);
        }
        const float gate = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(query_gate)[gate_offset + column]);
        attended *= 1.0f / (1.0f + expf(-gate));
        reinterpret_cast<__nv_bfloat16*>(output)[output_offset + column] = __float2bfloat16(attended);
    }
}

// Exact-layer v1 is an additive table-backed variant. The ordinary kernels
// above retain their MUFU functions and original rounding/contraction rules.
__device__ float exact_layer_block_sum(float sum, float* lanes)
{
    lanes[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1)
    {
        if (threadIdx.x < stride) lanes[threadIdx.x] = gs_layer_add(lanes[threadIdx.x], lanes[threadIdx.x + stride]);
        __syncthreads();
    }
    const float value = lanes[0];
    __syncthreads();
    return value;
}
__global__ void exact_layer_rms_norm_kernel(const uint16_t* input, const uint16_t* weight,
    uint16_t* output, int width, float epsilon, const float* seeds)
{
    const size_t offset = static_cast<size_t>(blockIdx.x) * width;
    float sum = 0.0f;
    for (int column = threadIdx.x; column < width; column += 256)
    {
        const float value = gs_layer_bf16(input[offset + column]);
        sum = gs_layer_fma(value, value, sum);
    }
    __shared__ float lanes[256];
    const float squared = exact_layer_block_sum(sum, lanes);
    const float inverse = gs_layer_inverse(squared, width, epsilon, seeds);
    for (int column = threadIdx.x; column < width; column += 256)
        output[offset + column] = gs_layer_write(gs_layer_scaled(input[offset + column], weight[column], inverse));
}
template<int StrideFactor>
__global__ void exact_layer_rope_kernel(const uint16_t* input, const uint16_t* weight, uint16_t* output,
    int width, int rotary, int position, float epsilon, const float* seeds, const float* rope)
{
    const uint16_t* source = input + static_cast<size_t>(blockIdx.x) * width * StrideFactor;
    uint16_t* destination = output + static_cast<size_t>(blockIdx.x) * width;
    float sum = 0.0f;
    for (int column = threadIdx.x; column < width; column += 256)
    {
        const float value = gs_layer_bf16(source[column]);
        sum = gs_layer_fma(value, value, sum);
    }
    __shared__ float lanes[256];
    const float squared = exact_layer_block_sum(sum, lanes);
    const float inverse = gs_layer_inverse(squared, width, epsilon, seeds);
    for (int pair = threadIdx.x; pair < rotary / 2; pair += 256)
    {
        const float left = gs_layer_scaled(source[pair], weight[pair], inverse);
        const float right = gs_layer_scaled(source[pair + rotary / 2], weight[pair + rotary / 2], inverse);
        const size_t at = static_cast<size_t>(position) * rotary + pair * 2;
        destination[pair] = gs_layer_write(gs_layer_rotary_left(left, right, rope[at], rope[at + 1]));
        destination[pair + rotary / 2] = gs_layer_write(gs_layer_rotary_right(left, right, rope[at], rope[at + 1]));
    }
    for (int column = rotary + threadIdx.x; column < width; column += 256)
        destination[column] = gs_layer_write(gs_layer_scaled(source[column], weight[column], inverse));
}
__global__ void exact_layer_gate_kernel(const uint16_t* query_gate, const uint16_t* attended,
    uint16_t* output, int count, int width, const float* denominators)
{
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < count; index += blockDim.x * gridDim.x)
    {
        const int head = index / width;
        const uint16_t gate = query_gate[static_cast<size_t>(head) * width * 2 + width + index % width];
        output[index] = gs_layer_write(gs_layer_div(gs_layer_bf16(attended[index]), denominators[gate]));
    }
}
__global__ void exact_layer_gate_table_kernel(float* denominators)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < 65536)
    {
        const float gate = gs_layer_bf16(static_cast<uint16_t>(index));
        const float value = gs_layer_add(1.0f, expf(-gate));
        denominators[index] = value != value ? gs_layer_float(0x7fc00000u) : value;
    }
}
bool exact_layer_range(const void* pointer, size_t bytes)
{
    return pointer && bytes && reinterpret_cast<uintptr_t>(pointer) <= UINTPTR_MAX - bytes;
}
bool exact_layer_overlap(const void* a, size_t an, const void* b, size_t bn)
{
    if (!exact_layer_range(a, an) || !exact_layer_range(b, bn)) return true;
    const uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x < y + bn && y < x + an;
}

cudaError_t launch_rotary_grouped_query_prepare_bf16(
    const uint16_t* query_and_gate,
    const uint16_t* norm_weight,
    uint16_t* query_work,
    int position,
    int query_heads,
    int head_dimension,
    int rotary_dimension,
    float rope_theta,
    float epsilon,
    cudaStream_t stream)
{
    if (!query_and_gate || !norm_weight || !query_work || position < 0 ||
        query_heads <= 0 || head_dimension <= 0 || head_dimension > Threads ||
        rotary_dimension <= 0 || rotary_dimension > head_dimension ||
        (rotary_dimension & 1) != 0 || rope_theta <= 1.0f || epsilon <= 0.0f)
        return cudaErrorInvalidValue;

    rotary_grouped_query_bf16_kernel<false><<<query_heads, Threads, 0, stream>>>(
        query_and_gate, norm_weight, query_work, position, query_heads,
        head_dimension, rotary_dimension, rope_theta, epsilon);
    return cudaGetLastError();
}

cudaError_t launch_rotary_grouped_key_value_append_mapped_bf16(
    const uint16_t* key,
    const uint16_t* value,
    const uint16_t* key_norm_weight,
    uint16_t* key_cache,
    uint16_t* value_cache,
    int position,
    int maximum_context_tokens,
    int cache_position,
    int maximum_cache_tokens,
    int key_value_heads,
    int head_dimension,
    int rotary_dimension,
    float rope_theta,
    float epsilon,
    cudaStream_t stream)
{
    if (!key || !value || !key_norm_weight || !key_cache || !value_cache ||
        position < 0 || position >= maximum_context_tokens || maximum_context_tokens <= 0 ||
        cache_position < 0 || cache_position >= maximum_cache_tokens || maximum_cache_tokens <= 0 ||
        key_value_heads <= 0 || head_dimension <= 0 || head_dimension > Threads ||
        rotary_dimension <= 0 || rotary_dimension > head_dimension ||
        (rotary_dimension & 1) != 0 || rope_theta <= 1.0f || epsilon <= 0.0f)
        return cudaErrorInvalidValue;

    rotary_grouped_key_bf16_kernel<false><<<key_value_heads, Threads, 0, stream>>>(
        key, key_norm_weight, key_cache, position, cache_position, key_value_heads,
        head_dimension, rotary_dimension, rope_theta, epsilon);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    const int values_per_token = key_value_heads * head_dimension;
    append_grouped_value_bf16_kernel<<<
        (values_per_token + Threads - 1) / Threads, Threads, 0, stream>>>(
        value, value_cache, cache_position, values_per_token);
    return cudaGetLastError();
}

cudaError_t launch_rotary_grouped_key_value_append_bf16(
    const uint16_t* key, const uint16_t* value, const uint16_t* key_norm_weight,
    uint16_t* key_cache, uint16_t* value_cache, int position,
    int maximum_context_tokens, int key_value_heads, int head_dimension,
    int rotary_dimension, float rope_theta, float epsilon, cudaStream_t stream)
{
    return launch_rotary_grouped_key_value_append_mapped_bf16(
        key, value, key_norm_weight, key_cache, value_cache, position,
        maximum_context_tokens, position, maximum_context_tokens,
        key_value_heads, head_dimension, rotary_dimension, rope_theta, epsilon, stream);
}

cudaError_t launch_sigmoid_attention_gate_bf16(
    const uint16_t* query_and_gate,
    const uint16_t* attended,
    uint16_t* output,
    int query_heads,
    int head_dimension,
    cudaStream_t stream)
{
    if (!query_and_gate || !attended || !output || query_heads <= 0 || head_dimension <= 0)
        return cudaErrorInvalidValue;
    const int value_count = query_heads * head_dimension;
    sigmoid_attention_gate_bf16_kernel<<<
        (value_count + Threads - 1) / Threads, Threads, 0, stream>>>(
        query_and_gate, attended, output, query_heads, head_dimension);
    return cudaGetLastError();
}

cudaError_t launch_dense_gated_grouped_query_decode_bf16(
    const uint16_t* query_gate,
    const uint16_t* key,
    const uint16_t* value,
    const uint16_t* query_norm_weight,
    const uint16_t* key_norm_weight,
    uint16_t* key_cache,
    uint16_t* value_cache,
    uint16_t* query_work,
    float* score_work,
    uint16_t* output,
    int position,
    int maximum_context_tokens,
    int query_heads,
    int key_value_heads,
    int head_dimension,
    int rotary_dimension,
    float rope_theta,
    float epsilon,
    cudaStream_t stream)
{
    if (!query_gate || !key || !value || !query_norm_weight || !key_norm_weight ||
        !key_cache || !value_cache || !query_work || !score_work || !output ||
        position < 0 || position >= maximum_context_tokens || maximum_context_tokens <= 0 ||
        query_heads <= 0 || key_value_heads <= 0 || query_heads % key_value_heads != 0 ||
        head_dimension <= 0 || head_dimension > Threads || rotary_dimension <= 0 ||
        rotary_dimension > head_dimension || (rotary_dimension & 1) != 0 ||
        rope_theta <= 1.0f || epsilon <= 0.0f)
        return cudaErrorInvalidValue;

    cudaError_t status = launch_rotary_grouped_query_prepare_bf16(
        query_gate, query_norm_weight, query_work, position, query_heads,
        head_dimension, rotary_dimension, rope_theta, epsilon, stream);
    if (status != cudaSuccess) return status;
    status = launch_rotary_grouped_key_value_append_bf16(
        key, value, key_norm_weight, key_cache, value_cache, position,
        maximum_context_tokens, key_value_heads, head_dimension,
        rotary_dimension, rope_theta, epsilon, stream);
    if (status != cudaSuccess) return status;
    dense_grouped_query_score_bf16_kernel<<<query_heads, Threads, 0, stream>>>(
        query_work, key_cache, score_work, position, query_heads, key_value_heads,
        head_dimension, maximum_context_tokens, 1.0f / sqrtf(static_cast<float>(head_dimension)));
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    dense_grouped_query_gated_value_bf16_kernel<<<query_heads, Threads, 0, stream>>>(
        query_gate, value_cache, score_work, output, position, query_heads,
        key_value_heads, head_dimension, maximum_context_tokens);
    return cudaGetLastError();
}

template <bool BFloat16Output>
__global__ void bf16_gemv_kernel(
    const uint16_t* weights,
    const uint16_t* input,
    void* output,
    int rows,
    int columns)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const size_t row_offset = static_cast<size_t>(row) * columns;
    float sum = 0.0f;
    for (int column = threadIdx.x; column < columns; column += blockDim.x)
    {
        const float weight = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(weights)[row_offset + column]);
        const float activation = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(input)[column]);
        sum = fmaf(weight, activation, sum);
    }
    __shared__ float reduction[Threads];
    const float result = block_sum(sum, reduction);
    if (threadIdx.x == 0)
    {
        if constexpr (BFloat16Output)
            reinterpret_cast<__nv_bfloat16*>(output)[row] = __float2bfloat16(result);
        else
            reinterpret_cast<float*>(output)[row] = result;
    }
}

cudaError_t launch_bf16_gemv(
    const uint16_t* weights,
    const uint16_t* input,
    void* output,
    int rows,
    int columns,
    int output_precision,
    cudaStream_t stream)
{
    if (!weights || !input || !output || rows <= 0 || columns <= 0 ||
        (output_precision != 0 && output_precision != 1))
        return cudaErrorInvalidValue;
    if (output_precision == 0)
        bf16_gemv_kernel<false><<<rows, Threads, 0, stream>>>(weights, input, output, rows, columns);
    else
        bf16_gemv_kernel<true><<<rows, Threads, 0, stream>>>(weights, input, output, rows, columns);
    return cudaGetLastError();
}

__global__ void image_flow_to_denoise_bf16_kernel(
    const uint16_t* latent,
    const uint16_t* positive_flow,
    const uint16_t* negative_flow,
    uint16_t* output,
    size_t element_count,
    float sigma,
    float guidance)
{
    const size_t pair = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t index = pair * 2u;
    if (index + 1u < element_count)
    {
        const float2 latent_value = __bfloat1622float2(
            reinterpret_cast<const __nv_bfloat162*>(latent)[pair]);
        const float2 positive_value = __bfloat1622float2(
            reinterpret_cast<const __nv_bfloat162*>(positive_flow)[pair]);
        const float2 negative_value = __bfloat1622float2(
            reinterpret_cast<const __nv_bfloat162*>(negative_flow)[pair]);
        const float guided_x = fmaf(guidance, positive_value.x - negative_value.x, negative_value.x);
        const float guided_y = fmaf(guidance, positive_value.y - negative_value.y, negative_value.y);
        reinterpret_cast<__nv_bfloat162*>(output)[pair] = __floats2bfloat162_rn(
            fmaf(-sigma, guided_x, latent_value.x),
            fmaf(-sigma, guided_y, latent_value.y));
        return;
    }

    if (index < element_count)
    {
        const float latent_value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(latent)[index]);
        const float positive_value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(positive_flow)[index]);
        const float negative_value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(negative_flow)[index]);
        const float guided = fmaf(guidance, positive_value - negative_value, negative_value);
        reinterpret_cast<__nv_bfloat16*>(output)[index] =
            __float2bfloat16(fmaf(-sigma, guided, latent_value));
    }
}

__global__ void image_fixed_attention_bf16_kernel(
    const uint16_t* query,
    const uint16_t* key,
    const uint16_t* value,
    uint16_t* output,
    int batch,
    int query_tokens,
    int key_tokens,
    int heads,
    int head_width,
    float scale)
{
    __shared__ float exchange[131];
    const int query_token = blockIdx.x;
    const int head = blockIdx.y;
    const int row = blockIdx.z;
    const int lane = threadIdx.x;
    if (row >= batch || query_token >= query_tokens || head >= heads || lane >= 128)
        return;

    const size_t query_base =
        ((static_cast<size_t>(row) * query_tokens + query_token) * heads + head) * head_width;
    float accumulator = 0.0f;
    if (lane == 0)
    {
        exchange[128] = -FLT_MAX;
        exchange[129] = 0.0f;
        exchange[130] = 0.0f;
    }
    __syncthreads();

    for (int token = 0; token < key_tokens; ++token)
    {
        const size_t key_base =
            ((static_cast<size_t>(row) * key_tokens + token) * heads + head) * head_width;
        float product = 0.0f;
        if (lane < head_width)
        {
            product = __bfloat162float(
                reinterpret_cast<const __nv_bfloat16*>(query)[query_base + lane]) *
                __bfloat162float(
                    reinterpret_cast<const __nv_bfloat16*>(key)[key_base + lane]);
        }
        exchange[lane] = product;
        __syncthreads();
        for (int width = 64; width > 0; width >>= 1)
        {
            if (lane < width)
                exchange[lane] += exchange[lane + width];
            __syncthreads();
        }
        if (lane == 0)
        {
            const float score = exchange[0] * scale;
            const float prior_maximum = exchange[128];
            const float next_maximum = fmaxf(prior_maximum, score);
            const float prior_scale = exchange[129] == 0.0f ? 0.0f : expf(prior_maximum - next_maximum);
            const float token_scale = expf(score - next_maximum);
            exchange[128] = next_maximum;
            exchange[129] = exchange[129] * prior_scale + token_scale;
            exchange[0] = prior_scale;
            exchange[130] = token_scale;
        }
        __syncthreads();
        if (lane < head_width)
        {
            const float token_value = __bfloat162float(
                reinterpret_cast<const __nv_bfloat16*>(value)[key_base + lane]);
            accumulator = fmaf(token_value, exchange[130], accumulator * exchange[0]);
        }
        __syncthreads();
    }

    if (lane < head_width)
    {
        reinterpret_cast<__nv_bfloat16*>(output)[query_base + lane] =
            __float2bfloat16(exchange[129] > 0.0f ? accumulator / exchange[129] : 0.0f);
    }
}

__global__ void image_low_rank_down_bf16_kernel(
    const uint16_t* input,
    const uint16_t* down,
    uint16_t* workspace,
    int rows,
    int input_width,
    int rank)
{
    const int row = blockIdx.x;
    const int rank_index = blockIdx.y;
    if (row >= rows || rank_index >= rank)
        return;
    float sum = 0.0f;
    for (int input_index = threadIdx.x; input_index < input_width; input_index += blockDim.x)
    {
        const float activation = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(input)[
                static_cast<size_t>(row) * input_width + input_index]);
        const float weight = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(down)[
                static_cast<size_t>(rank_index) * input_width + input_index]);
        sum = fmaf(activation, weight, sum);
    }
    __shared__ float reduction[Threads];
    const float result = block_sum(sum, reduction);
    if (threadIdx.x == 0)
    {
        reinterpret_cast<__nv_bfloat16*>(workspace)[
            static_cast<size_t>(row) * rank + rank_index] = __float2bfloat16(result);
    }
}

__global__ void image_low_rank_up_add_bf16_rank32_kernel(
    const uint16_t* workspace,
    const uint16_t* up,
    uint16_t* output,
    int rows,
    int output_width,
    float scale)
{
    const int row = blockIdx.x;
    const int output_index = blockIdx.y;
    const int rank_index = threadIdx.x;
    if (row >= rows || output_index >= output_width || rank_index >= 32)
        return;
    const float activation = __bfloat162float(
        reinterpret_cast<const __nv_bfloat16*>(workspace)[
            static_cast<size_t>(row) * 32 + rank_index]);
    const float weight = __bfloat162float(
        reinterpret_cast<const __nv_bfloat16*>(up)[
            static_cast<size_t>(output_index) * 32 + rank_index]);
    float sum = warp_sum(activation * weight);
    if (rank_index == 0)
    {
        const size_t output_offset = static_cast<size_t>(row) * output_width + output_index;
        const float prior = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(output)[output_offset]);
        reinterpret_cast<__nv_bfloat16*>(output)[output_offset] =
            __float2bfloat16(fmaf(scale, sum, prior));
    }
}

__global__ void image_activation_bf16_kernel(
    const uint16_t* input,
    uint16_t* output,
    int value_count,
    int activation)
{
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
        index < value_count; index += blockDim.x * gridDim.x)
    {
        const float value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(input)[index]);
        const float result = activation == 0
            ? value / (1.0f + expf(-value))
            : 0.5f * value * (1.0f + erff(value * 0.7071067811865475f));
        reinterpret_cast<__nv_bfloat16*>(output)[index] = __float2bfloat16(result);
    }
}

__global__ void image_timestep_embedding_bf16_kernel(
    const float* timesteps,
    uint16_t* output,
    int rows,
    int channels)
{
    const int half = channels / 2;
    const int value_count = rows * channels;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
        index < value_count; index += blockDim.x * gridDim.x)
    {
        const int row = index / channels;
        const int column = index % channels;
        const int frequency = column < half ? column : column - half;
        const float exponent = -logf(10000.0f) * frequency / static_cast<float>(half);
        const float angle = timesteps[row] * expf(exponent);
        const float value = column < half ? cosf(angle) : sinf(angle);
        reinterpret_cast<__nv_bfloat16*>(output)[index] = __float2bfloat16(value);
    }
}

__global__ void image_rms_norm_bf16_kernel(
    const uint16_t* input,
    const uint16_t* weight,
    uint16_t* output,
    int rows,
    int width,
    float epsilon)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const size_t offset = static_cast<size_t>(row) * width;
    float squared = 0.0f;
    for (int column = threadIdx.x; column < width; column += blockDim.x)
    {
        const float value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(input)[offset + column]);
        squared = fmaf(value, value, squared);
    }
    __shared__ float reduction[Threads];
    const float squared_sum = block_sum(squared, reduction);
    __shared__ float inverse_rms;
    if (threadIdx.x == 0) inverse_rms = rsqrtf(squared_sum / width + epsilon);
    __syncthreads();
    for (int column = threadIdx.x; column < width; column += blockDim.x)
    {
        const float value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(input)[offset + column]);
        const float scale = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(weight)[column]);
        reinterpret_cast<__nv_bfloat16*>(output)[offset + column] =
            __float2bfloat16(value * inverse_rms * scale);
    }
}

__global__ void image_patch_ncthw_bf16_kernel(
    const uint16_t* input,
    uint16_t* output,
    int batch,
    int input_channels,
    int packed_channels,
    int patch_t,
    int patch_h,
    int patch_w,
    int latent_t,
    int latent_h,
    int latent_w)
{
    const int feature_width = packed_channels * patch_t * patch_h * patch_w;
    const size_t value_count = static_cast<size_t>(batch) * latent_t * latent_h * latent_w * feature_width;
    const int input_t = latent_t * patch_t;
    const int input_h = latent_h * patch_h;
    const int input_w = latent_w * patch_w;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        index < value_count; index += static_cast<size_t>(blockDim.x) * gridDim.x)
    {
        size_t cursor = index;
        const int feature = static_cast<int>(cursor % feature_width); cursor /= feature_width;
        const int x = static_cast<int>(cursor % latent_w); cursor /= latent_w;
        const int y = static_cast<int>(cursor % latent_h); cursor /= latent_h;
        const int frame = static_cast<int>(cursor % latent_t); cursor /= latent_t;
        const int batch_index = static_cast<int>(cursor);
        int feature_cursor = feature;
        const int px = feature_cursor % patch_w; feature_cursor /= patch_w;
        const int py = feature_cursor % patch_h; feature_cursor /= patch_h;
        const int pt = feature_cursor % patch_t; feature_cursor /= patch_t;
        const int channel = feature_cursor;
        if (channel >= input_channels)
        {
            reinterpret_cast<__nv_bfloat16*>(output)[index] = __float2bfloat16(0.0f);
            continue;
        }
        const size_t source = ((((static_cast<size_t>(batch_index) * input_channels + channel) * input_t +
            frame * patch_t + pt) * input_h + y * patch_h + py) * input_w + x * patch_w + px);
        reinterpret_cast<__nv_bfloat16*>(output)[index] =
            reinterpret_cast<const __nv_bfloat16*>(input)[source];
    }
}

__global__ void image_layer_norm_adaln_bf16_kernel(
    const uint16_t* input,
    const uint16_t* shift,
    const uint16_t* scale,
    uint16_t* output,
    int rows,
    int width,
    float epsilon)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const size_t offset = static_cast<size_t>(row) * width;
    float sum = 0.0f;
    for (int column = threadIdx.x; column < width; column += blockDim.x)
        sum += __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(input)[offset + column]);
    __shared__ float reduction[Threads];
    const float mean = block_sum(sum, reduction) / static_cast<float>(width);
    float squared = 0.0f;
    for (int column = threadIdx.x; column < width; column += blockDim.x)
    {
        const float centered = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(input)[offset + column]) - mean;
        squared = fmaf(centered, centered, squared);
    }
    const float variance = block_sum(squared, reduction) / static_cast<float>(width);
    __shared__ float inverse_standard_deviation;
    if (threadIdx.x == 0) inverse_standard_deviation = rsqrtf(variance + epsilon);
    __syncthreads();
    for (int column = threadIdx.x; column < width; column += blockDim.x)
    {
        const float value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(input)[offset + column]);
        const float shift_value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(shift)[column]);
        const float scale_value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(scale)[column]);
        reinterpret_cast<__nv_bfloat16*>(output)[offset + column] = __float2bfloat16(
            (value - mean) * inverse_standard_deviation * (1.0f + scale_value) + shift_value);
    }
}

__global__ void image_qk_norm_rotary_bf16_kernel(
    const uint16_t* input,
    const uint16_t* weight,
    const float* rope,
    uint16_t* output,
    int tokens,
    int heads,
    int head_width,
    float epsilon)
{
    const int vector = blockIdx.x;
    const int vector_count = tokens * heads;
    if (vector >= vector_count) return;
    const int token = vector / heads;
    const size_t offset = static_cast<size_t>(vector) * head_width;
    float squared = 0.0f;
    for (int column = threadIdx.x; column < head_width; column += blockDim.x)
    {
        const float value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(input)[offset + column]);
        squared = fmaf(value, value, squared);
    }
    __shared__ float reduction[Threads];
    const float squared_sum = block_sum(squared, reduction);
    __shared__ float inverse_rms;
    if (threadIdx.x == 0) inverse_rms = rsqrtf(squared_sum / head_width + epsilon);
    __syncthreads();
    const int half = head_width / 2;
    for (int pair = threadIdx.x; pair < half; pair += blockDim.x)
    {
        const float left = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(input)[offset + pair]) * inverse_rms *
            __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(weight)[pair]);
        const float right = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(input)[offset + pair + half]) * inverse_rms *
            __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(weight)[pair + half]);
        if (rope)
        {
            const size_t matrix = (static_cast<size_t>(token) * half + pair) * 4;
            reinterpret_cast<__nv_bfloat16*>(output)[offset + pair] =
                __float2bfloat16(rope[matrix] * left + rope[matrix + 1] * right);
            reinterpret_cast<__nv_bfloat16*>(output)[offset + pair + half] =
                __float2bfloat16(rope[matrix + 2] * left + rope[matrix + 3] * right);
        }
        else
        {
            reinterpret_cast<__nv_bfloat16*>(output)[offset + pair] = __float2bfloat16(left);
            reinterpret_cast<__nv_bfloat16*>(output)[offset + pair + half] = __float2bfloat16(right);
        }
    }
}

__global__ void image_gated_residual_bf16_kernel(
    const uint16_t* residual,
    const uint16_t* update,
    const uint16_t* gate,
    uint16_t* output,
    int rows,
    int width)
{
    const int value_count = rows * width;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
        index < value_count; index += blockDim.x * gridDim.x)
    {
        const int column = index % width;
        const float residual_value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(residual)[index]);
        const float update_value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(update)[index]);
        const float gate_value = __bfloat162float(
            reinterpret_cast<const __nv_bfloat16*>(gate)[column]);
        reinterpret_cast<__nv_bfloat16*>(output)[index] =
            __float2bfloat16(fmaf(gate_value, update_value, residual_value));
    }
}

__global__ void image_unpatch_ncthw_bf16_kernel(
    const uint16_t* input,
    uint16_t* output,
    int batch,
    int patch_t,
    int patch_h,
    int patch_w,
    int channels,
    int latent_t,
    int latent_h,
    int latent_w)
{
    const int output_t = latent_t * patch_t;
    const int output_h = latent_h * patch_h;
    const int output_w = latent_w * patch_w;
    const size_t value_count = static_cast<size_t>(batch) * channels * output_t * output_h * output_w;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        index < value_count; index += static_cast<size_t>(blockDim.x) * gridDim.x)
    {
        size_t cursor = index;
        const int output_x = static_cast<int>(cursor % output_w); cursor /= output_w;
        const int output_y = static_cast<int>(cursor % output_h); cursor /= output_h;
        const int output_frame = static_cast<int>(cursor % output_t); cursor /= output_t;
        const int channel = static_cast<int>(cursor % channels); cursor /= channels;
        const int batch_index = static_cast<int>(cursor);
        const int x = output_x / patch_w;
        const int y = output_y / patch_h;
        const int frame = output_frame / patch_t;
        const int px = output_x % patch_w;
        const int py = output_y % patch_h;
        const int pt = output_frame % patch_t;
        const int feature = (((py * patch_w + px) * patch_t + pt) * channels + channel);
        const int feature_width = patch_h * patch_w * patch_t * channels;
        const size_t source = (((static_cast<size_t>(batch_index) * latent_t + frame) * latent_h + y) * latent_w + x) * feature_width + feature;
        reinterpret_cast<__nv_bfloat16*>(output)[index] =
            reinterpret_cast<const __nv_bfloat16*>(input)[source];
    }
}
}

GLYPHSHELL_EXPORT int glyphshell_grouped_qgemv_probe(int device, int* major, int* minor)
{
    if (!major || !minor) return static_cast<int>(cudaErrorInvalidValue);
    if (device < 0)
    {
        const cudaError_t current = cudaGetDevice(&device);
        if (current != cudaSuccess) return static_cast<int>(current);
    }
    cudaDeviceProp properties{};
    const cudaError_t status = cudaGetDeviceProperties(&properties, device);
    if (status != cudaSuccess) return static_cast<int>(status);
    *major = properties.major;
    *minor = properties.minor;
    return properties.major >= 8 ? 0 : static_cast<int>(cudaErrorNotSupported);
}

GLYPHSHELL_EXPORT int glyphshell_image_blas_create(void** handle)
{
    if (!handle) return static_cast<int>(CUBLAS_STATUS_INVALID_VALUE);
    cublasHandle_t value = nullptr;
    cublasStatus_t status = cublasCreate(&value);
    if (status != CUBLAS_STATUS_SUCCESS) return static_cast<int>(status);
    status = cublasSetMathMode(value, CUBLAS_TENSOR_OP_MATH);
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        cublasDestroy(value);
        return static_cast<int>(status);
    }
    *handle = value;
    return 0;
}

GLYPHSHELL_EXPORT int glyphshell_image_blas_destroy(void* handle)
{
    return handle
        ? static_cast<int>(cublasDestroy(reinterpret_cast<cublasHandle_t>(handle)))
        : static_cast<int>(CUBLAS_STATUS_INVALID_VALUE);
}

GLYPHSHELL_EXPORT int glyphshell_image_bf16_linear_launch(
    void* handle,
    const uint16_t* weights,
    const uint16_t* input,
    uint16_t* output,
    int rows,
    int input_width,
    int output_width,
    void* stream)
{
    if (!handle || !weights || !input || !output || rows <= 0 ||
        input_width <= 0 || output_width <= 0)
        return static_cast<int>(CUBLAS_STATUS_INVALID_VALUE);
    cublasHandle_t blas = reinterpret_cast<cublasHandle_t>(handle);
    cublasStatus_t status = cublasSetStream(blas, reinterpret_cast<cudaStream_t>(stream));
    if (status != CUBLAS_STATUS_SUCCESS) return static_cast<int>(status);
    constexpr float alpha = 1.0f;
    constexpr float beta = 0.0f;
    // Row-major output = input[M,K] * weights[N,K]^T. Reinterpret the
    // buffers as column-major and compute output^T = weights * input^T.
    return static_cast<int>(cublasGemmEx(
        blas,
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        output_width,
        rows,
        input_width,
        &alpha,
        weights,
        CUDA_R_16BF,
        input_width,
        input,
        CUDA_R_16BF,
        input_width,
        &beta,
        output,
        CUDA_R_16BF,
        output_width,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

GLYPHSHELL_EXPORT int glyphshell_image_activation_bf16_launch(
    const uint16_t* input,
    uint16_t* output,
    int value_count,
    int activation,
    void* stream)
{
    if (!input || !output || value_count <= 0 || activation < 0 || activation > 1)
        return static_cast<int>(cudaErrorInvalidValue);
    const int blocks = (value_count + Threads - 1) / Threads;
    image_activation_bf16_kernel<<<blocks, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        input, output, value_count, activation);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_image_timestep_embedding_bf16_launch(
    const float* timesteps,
    uint16_t* output,
    int rows,
    int channels,
    void* stream)
{
    if (!timesteps || !output || rows <= 0 || channels <= 0 || (channels & 1) != 0)
        return static_cast<int>(cudaErrorInvalidValue);
    const int values = rows * channels;
    const int blocks = (values + Threads - 1) / Threads;
    image_timestep_embedding_bf16_kernel<<<blocks, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        timesteps, output, rows, channels);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_image_rms_norm_bf16_launch(
    const uint16_t* input,
    const uint16_t* weight,
    uint16_t* output,
    int rows,
    int width,
    float epsilon,
    void* stream)
{
    if (!input || !weight || !output || rows <= 0 || width <= 0 ||
        !isfinite(epsilon) || epsilon <= 0.0f)
        return static_cast<int>(cudaErrorInvalidValue);
    image_rms_norm_bf16_kernel<<<rows, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        input, weight, output, rows, width, epsilon);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_image_patch_ncthw_bf16_launch(
    const uint16_t* input,
    uint16_t* output,
    int batch,
    int input_channels,
    int packed_channels,
    int patch_t,
    int patch_h,
    int patch_w,
    int latent_t,
    int latent_h,
    int latent_w,
    void* stream)
{
    if (!input || !output || batch <= 0 || input_channels <= 0 || packed_channels < input_channels ||
        patch_t <= 0 || patch_h <= 0 || patch_w <= 0 || latent_t <= 0 || latent_h <= 0 || latent_w <= 0)
        return static_cast<int>(cudaErrorInvalidValue);
    const size_t values = static_cast<size_t>(batch) * latent_t * latent_h * latent_w *
        packed_channels * patch_t * patch_h * patch_w;
    const int blocks = static_cast<int>((values + Threads - 1) / Threads);
    image_patch_ncthw_bf16_kernel<<<blocks, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        input, output, batch, input_channels, packed_channels, patch_t, patch_h, patch_w,
        latent_t, latent_h, latent_w);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_image_layer_norm_adaln_bf16_launch(
    const uint16_t* input,
    const uint16_t* shift,
    const uint16_t* scale,
    uint16_t* output,
    int rows,
    int width,
    float epsilon,
    void* stream)
{
    if (!input || !shift || !scale || !output || rows <= 0 || width <= 0 ||
        !isfinite(epsilon) || epsilon <= 0.0f)
        return static_cast<int>(cudaErrorInvalidValue);
    image_layer_norm_adaln_bf16_kernel<<<rows, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        input, shift, scale, output, rows, width, epsilon);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_image_qk_norm_rotary_bf16_launch(
    const uint16_t* input,
    const uint16_t* weight,
    const float* rope,
    uint16_t* output,
    int tokens,
    int heads,
    int head_width,
    float epsilon,
    void* stream)
{
    if (!input || !weight || !output || tokens <= 0 || heads <= 0 || head_width <= 0 ||
        (head_width & 1) != 0 || !isfinite(epsilon) || epsilon <= 0.0f)
        return static_cast<int>(cudaErrorInvalidValue);
    image_qk_norm_rotary_bf16_kernel<<<tokens * heads, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        input, weight, rope, output, tokens, heads, head_width, epsilon);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_image_gated_residual_bf16_launch(
    const uint16_t* residual,
    const uint16_t* update,
    const uint16_t* gate,
    uint16_t* output,
    int rows,
    int width,
    void* stream)
{
    if (!residual || !update || !gate || !output || rows <= 0 || width <= 0)
        return static_cast<int>(cudaErrorInvalidValue);
    const int values = rows * width;
    const int blocks = (values + Threads - 1) / Threads;
    image_gated_residual_bf16_kernel<<<blocks, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        residual, update, gate, output, rows, width);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_image_unpatch_ncthw_bf16_launch(
    const uint16_t* input,
    uint16_t* output,
    int batch,
    int patch_t,
    int patch_h,
    int patch_w,
    int channels,
    int latent_t,
    int latent_h,
    int latent_w,
    void* stream)
{
    if (!input || !output || batch <= 0 || patch_t <= 0 || patch_h <= 0 || patch_w <= 0 ||
        channels <= 0 || latent_t <= 0 || latent_h <= 0 || latent_w <= 0)
        return static_cast<int>(cudaErrorInvalidValue);
    const size_t values = static_cast<size_t>(batch) * channels * latent_t * patch_t *
        latent_h * patch_h * latent_w * patch_w;
    const int blocks = static_cast<int>((values + Threads - 1) / Threads);
    image_unpatch_ncthw_bf16_kernel<<<blocks, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        input, output, batch, patch_t, patch_h, patch_w, channels, latent_t, latent_h, latent_w);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_image_flow_to_denoise_bf16_launch(
    const uint16_t* latent,
    const uint16_t* positive_flow,
    const uint16_t* negative_flow,
    uint16_t* output,
    int64_t element_count,
    float sigma,
    float guidance,
    void* stream)
{
    if (!latent || !positive_flow || !negative_flow || !output || element_count <= 0 ||
        !isfinite(sigma) || !isfinite(guidance))
        return static_cast<int>(cudaErrorInvalidValue);
    const size_t pairs = (static_cast<size_t>(element_count) + 1u) / 2u;
    const int blocks = static_cast<int>((pairs + Threads - 1u) / Threads);
    image_flow_to_denoise_bf16_kernel<<<
        blocks, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        latent, positive_flow, negative_flow, output,
        static_cast<size_t>(element_count), sigma, guidance);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_image_fixed_attention_bf16_launch(
    const uint16_t* query,
    const uint16_t* key,
    const uint16_t* value,
    uint16_t* output,
    int batch,
    int query_tokens,
    int key_tokens,
    int heads,
    int head_width,
    float scale,
    void* stream)
{
    if (!query || !key || !value || !output || batch <= 0 || query_tokens <= 0 ||
        key_tokens <= 0 || heads <= 0 || head_width <= 0 || head_width > 128 || !isfinite(scale))
        return static_cast<int>(cudaErrorInvalidValue);
    image_fixed_attention_bf16_kernel<<<
        dim3(query_tokens, heads, batch), 128, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        query, key, value, output, batch, query_tokens, key_tokens, heads, head_width, scale);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_image_low_rank_bypass_bf16_launch(
    const uint16_t* input,
    const uint16_t* down,
    const uint16_t* up,
    uint16_t* workspace,
    uint16_t* output,
    int rows,
    int input_width,
    int output_width,
    int rank,
    float scale,
    void* stream)
{
    if (!input || !down || !up || !workspace || !output || rows <= 0 || input_width <= 0 ||
        output_width <= 0 || rank != 32 || output_width > 65535 || !isfinite(scale))
        return static_cast<int>(cudaErrorInvalidValue);
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    image_low_rank_down_bf16_kernel<<<dim3(rows, rank), Threads, 0, cuda_stream>>>(
        input, down, workspace, rows, input_width, rank);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return static_cast<int>(status);
    image_low_rank_up_add_bf16_rank32_kernel<<<dim3(rows, output_width), 32, 0, cuda_stream>>>(
        workspace, up, output, rows, output_width, scale);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_image_flow_to_denoise_bf16_host(
    const uint16_t* host_latent,
    const uint16_t* host_positive_flow,
    const uint16_t* host_negative_flow,
    uint16_t* host_output,
    int element_count,
    float sigma,
    float guidance)
{
    if (!host_latent || !host_positive_flow || !host_negative_flow || !host_output ||
        element_count <= 0 || !isfinite(sigma) || !isfinite(guidance))
        return static_cast<int>(cudaErrorInvalidValue);
    const size_t bytes = static_cast<size_t>(element_count) * sizeof(uint16_t);
    uint16_t* latent = nullptr;
    uint16_t* positive_flow = nullptr;
    uint16_t* negative_flow = nullptr;
    uint16_t* output = nullptr;
    cudaError_t status = cudaMalloc(&latent, bytes);
    if (status == cudaSuccess) status = cudaMalloc(&positive_flow, bytes);
    if (status == cudaSuccess) status = cudaMalloc(&negative_flow, bytes);
    if (status == cudaSuccess) status = cudaMalloc(&output, bytes);
    if (status == cudaSuccess) status = cudaMemcpy(latent, host_latent, bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(positive_flow, host_positive_flow, bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(negative_flow, host_negative_flow, bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess)
        status = static_cast<cudaError_t>(glyphshell_image_flow_to_denoise_bf16_launch(
            latent, positive_flow, negative_flow, output, element_count, sigma, guidance, nullptr));
    if (status == cudaSuccess) status = cudaDeviceSynchronize();
    if (status == cudaSuccess) status = cudaMemcpy(host_output, output, bytes, cudaMemcpyDeviceToHost);
    if (output) cudaFree(output);
    if (negative_flow) cudaFree(negative_flow);
    if (positive_flow) cudaFree(positive_flow);
    if (latent) cudaFree(latent);
    return static_cast<int>(status);
}

GLYPHSHELL_EXPORT int glyphshell_bf16_gemv_launch(
    const uint16_t* device_weights,
    const uint16_t* device_input,
    void* device_output,
    int rows,
    int columns,
    int output_precision,
    void* stream)
{
    return static_cast<int>(launch_bf16_gemv(
        device_weights, device_input, device_output, rows, columns,
        output_precision, reinterpret_cast<cudaStream_t>(stream)));
}

// Bounded device generation for the immutable gate table. This computes the
// attention denominator, never the MLP SiLU function. Generation/persistence is
// explicit and outside model execution; runtime kernels only read frozen bytes.
GLYPHSHELL_EXPORT int glyphshell_exact_layer_gate_table_fp32_launch(float* denominators, void* stream)
{
    if (!stream || !exact_layer_range(denominators, 65536 * sizeof(float))) return static_cast<int>(cudaErrorInvalidValue);
    exact_layer_gate_table_kernel<<<256, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(denominators);
    return static_cast<int>(cudaGetLastError());
}
GLYPHSHELL_EXPORT int glyphshell_exact_layer_rms_norm_bf16_launch(
    const uint16_t* input, const uint16_t* weight, uint16_t* output,
    int vectors, int width, float epsilon, const float* seeds, void* stream)
{
    if (!stream || vectors <= 0 || width <= 0 || width > 65536 ||
        static_cast<int64_t>(vectors) * width > INT_MAX || !isfinite(epsilon) || epsilon <= 0 || !seeds)
        return static_cast<int>(cudaErrorInvalidValue);
    const size_t bytes = static_cast<size_t>(vectors) * width * 2;
    if (!exact_layer_range(input, bytes) || !exact_layer_range(output, bytes) ||
        (input != output && exact_layer_overlap(input, bytes, output, bytes)) ||
        exact_layer_overlap(weight, static_cast<size_t>(width) * 2, output, bytes) ||
        exact_layer_overlap(seeds, 512 * sizeof(float), output, bytes))
        return static_cast<int>(cudaErrorInvalidValue);
    exact_layer_rms_norm_kernel<<<vectors, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        input, weight, output, width, epsilon, seeds);
    return static_cast<int>(cudaGetLastError());
}
GLYPHSHELL_EXPORT int glyphshell_exact_layer_query_bf16_launch(
    const uint16_t* input, const uint16_t* weight, uint16_t* output, int position, int context,
    int heads, int width, int rotary, float epsilon, const float* seeds, const float* rope, void* stream)
{
    if (!stream || heads <= 0 || width <= 0 || width > 256 || static_cast<int64_t>(heads) * width * 2 > INT_MAX ||
        context <= 0 || position < 0 || position >= context || rotary <= 0 || rotary > width || (rotary & 1) ||
        !isfinite(epsilon) || epsilon <= 0 || !seeds || !rope)
        return static_cast<int>(cudaErrorInvalidValue);
    const size_t bytes = static_cast<size_t>(heads) * width * 2;
    if (!exact_layer_range(input, bytes * 2) || !exact_layer_range(output, bytes) ||
        exact_layer_overlap(input, bytes * 2, output, bytes) || exact_layer_overlap(weight, width * 2, output, bytes) ||
        exact_layer_overlap(seeds, 512 * sizeof(float), output, bytes) ||
        exact_layer_overlap(rope, static_cast<size_t>(context) * rotary * sizeof(float), output, bytes))
        return static_cast<int>(cudaErrorInvalidValue);
    exact_layer_rope_kernel<2><<<heads, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        input, weight, output, width, rotary, position, epsilon, seeds, rope);
    return static_cast<int>(cudaGetLastError());
}
GLYPHSHELL_EXPORT int glyphshell_exact_layer_append_mapped_bf16_launch(
    const uint16_t* key, const uint16_t* value, const uint16_t* weight, uint16_t* key_cache, uint16_t* value_cache,
    int position, int context, int physical_token, int capacity, int heads, int width, int rotary,
    float epsilon, const float* seeds, const float* rope, void* stream)
{
    if (!stream || heads <= 0 || width <= 0 || width > 256 || static_cast<int64_t>(heads) * width > INT_MAX ||
        context <= 0 || position < 0 || position >= context || capacity <= 0 || physical_token < 0 || physical_token >= capacity ||
        rotary <= 0 || rotary > width || (rotary & 1) || !isfinite(epsilon) || epsilon <= 0 || !seeds || !rope)
        return static_cast<int>(cudaErrorInvalidValue);
    const size_t bytes = static_cast<size_t>(heads) * width * 2;
    const size_t cache_bytes = static_cast<size_t>(capacity) * bytes;
    if (!exact_layer_range(key, bytes) || !exact_layer_range(value, bytes) ||
        exact_layer_overlap(key_cache, cache_bytes, value_cache, cache_bytes) ||
        exact_layer_overlap(key, bytes, key_cache, cache_bytes) || exact_layer_overlap(value, bytes, key_cache, cache_bytes) ||
        exact_layer_overlap(key, bytes, value_cache, cache_bytes) || exact_layer_overlap(value, bytes, value_cache, cache_bytes) ||
        exact_layer_overlap(weight, width * 2, key_cache, cache_bytes) || exact_layer_overlap(weight, width * 2, value_cache, cache_bytes) ||
        exact_layer_overlap(seeds, 512 * sizeof(float), key_cache, cache_bytes) ||
        exact_layer_overlap(seeds, 512 * sizeof(float), value_cache, cache_bytes) ||
        exact_layer_overlap(rope, static_cast<size_t>(context) * rotary * sizeof(float), key_cache, cache_bytes) ||
        exact_layer_overlap(rope, static_cast<size_t>(context) * rotary * sizeof(float), value_cache, cache_bytes))
        return static_cast<int>(cudaErrorInvalidValue);
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    exact_layer_rope_kernel<1><<<heads, 256, 0, cuda_stream>>>(
        key, weight, key_cache + static_cast<size_t>(physical_token) * heads * width,
        width, rotary, position, epsilon, seeds, rope);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return static_cast<int>(status);
    const int count = heads * width;
    append_grouped_value_bf16_kernel<<<static_cast<int>((static_cast<int64_t>(count) + 255) / 256), 256, 0, cuda_stream>>>(value, value_cache, physical_token, count);
    return static_cast<int>(cudaGetLastError());
}
GLYPHSHELL_EXPORT int glyphshell_exact_layer_gate_bf16_launch(
    const uint16_t* query_gate, const uint16_t* attended, uint16_t* output,
    int heads, int width, const float* denominators, void* stream)
{
    if (!stream || heads <= 0 || width <= 0 || static_cast<int64_t>(heads) * width > INT_MAX - 255 || !denominators)
        return static_cast<int>(cudaErrorInvalidValue);
    const int count = heads * width;
    const size_t bytes = static_cast<size_t>(count) * 2;
    if (!exact_layer_range(attended, bytes) || !exact_layer_range(output, bytes) ||
        exact_layer_overlap(query_gate, bytes * 2, output, bytes) ||
        (attended != output && exact_layer_overlap(attended, bytes, output, bytes)) ||
        exact_layer_overlap(denominators, 65536 * sizeof(float), output, bytes))
        return static_cast<int>(cudaErrorInvalidValue);
    exact_layer_gate_kernel<<<(count + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        query_gate, attended, output, count, width, denominators);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_rms_norm_bf16_launch(
    const uint16_t* input,
    const uint16_t* weight,
    uint16_t* output,
    int vector_count,
    int width,
    float epsilon,
    void* stream)
{
    if (!input || !weight || !output || vector_count <= 0 || width <= 0 || epsilon <= 0.0f)
        return static_cast<int>(cudaErrorInvalidValue);
    rms_norm_bf16_kernel<true><<<vector_count, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        input, weight, output, vector_count, width, epsilon);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_rms_norm_gated_bf16_launch(
    const uint16_t* input,
    const uint16_t* weight,
    uint16_t* output,
    int vector_count,
    int width,
    float epsilon,
    void* stream)
{
    if (!input || !weight || !output || vector_count <= 0 || width <= 0 || epsilon <= 0.0f)
        return static_cast<int>(cudaErrorInvalidValue);
    rms_norm_bf16_kernel<false><<<vector_count, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        input, weight, output, vector_count, width, epsilon);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_residual_add_bf16_launch(
    const uint16_t* left,
    const uint16_t* right,
    uint16_t* output,
    int value_count,
    void* stream)
{
    if (!left || !right || !output || value_count <= 0)
        return static_cast<int>(cudaErrorInvalidValue);
    const int blocks = (value_count + Threads - 1) / Threads;
    residual_add_bf16_kernel<<<blocks, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        left, right, output, value_count);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_silu_multiply_bf16_launch(
    const uint16_t* gate,
    const uint16_t* up,
    uint16_t* output,
    int value_count,
    void* stream)
{
    if (!gate || !up || !output || value_count <= 0)
        return static_cast<int>(cudaErrorInvalidValue);
    const int blocks = (value_count + Threads - 1) / Threads;
    silu_multiply_bf16_kernel<<<blocks, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        gate, up, output, value_count);
    return static_cast<int>(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// CPU/GPU orchestration consumers (design section 3). The status word lives
// in a mapped host page and is read through its device pointer after the
// stream's GEQ wait on the done word released; the CPU stored status before
// done, so a nonzero status is always visible here when the phase aborted.
// On abort the consumers never read the CPU output: they write finite data
// (out = residual, or zeros for a merged slice) and raise the token's
// aborted word so the driver poisons the state.
__global__ void gated_consume_bf16_kernel(
    const uint32_t* status,
    const uint16_t* cpu_down,
    const uint16_t* residual,
    uint16_t* mlp_down,
    uint16_t* output,
    uint32_t* token_aborted,
    int value_count)
{
    const uint32_t phase_status = *reinterpret_cast<const volatile uint32_t*>(status);
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (phase_status != 0u)
    {
        if (index == 0) atomicExch(token_aborted, 1u);
        for (int i = index; i < value_count; i += blockDim.x * gridDim.x)
        {
            mlp_down[i] = 0;
            output[i] = residual[i];
        }
        return;
    }
    for (int i = index; i < value_count; i += blockDim.x * gridDim.x)
    {
        const __nv_bfloat16 down = reinterpret_cast<const volatile __nv_bfloat16*>(cpu_down)[i];
        reinterpret_cast<__nv_bfloat16*>(mlp_down)[i] = down;
        const float sum = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(residual)[i]) + __bfloat162float(down);
        reinterpret_cast<__nv_bfloat16*>(output)[i] = __float2bfloat16(sum);
    }
}

__global__ void gated_consume_bf16_wide_kernel(
    const uint32_t* status,
    const uint16_t* cpu_down,
    const uint16_t* residual,
    uint16_t* mlp_down,
    uint16_t* output,
    uint32_t* token_aborted,
    int value_count)
{
    __shared__ uint32_t phase_status;
    if (threadIdx.x == 0)
        phase_status = *reinterpret_cast<const volatile uint32_t*>(status);
    __syncthreads();

    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (phase_status != 0u)
    {
        if (index == 0) atomicExch(token_aborted, 1u);
        for (int i = index; i < value_count; i += blockDim.x * gridDim.x)
        {
            mlp_down[i] = 0;
            output[i] = residual[i];
        }
        return;
    }

    const int group_count = value_count / 8;
    for (int group = index; group < group_count; group += blockDim.x * gridDim.x)
    {
        union Bfloat16x8
        {
            uint4 words;
            __nv_bfloat16 values[8];
        } down_values;
        down_values.words = __ldcv(reinterpret_cast<const uint4*>(cpu_down) + group);
        const int first = group * 8;
#pragma unroll
        for (int offset = 0; offset < 8; ++offset)
        {
            const int i = first + offset;
            const __nv_bfloat16 down = down_values.values[offset];
            reinterpret_cast<__nv_bfloat16*>(mlp_down)[i] = down;
            const float sum = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(residual)[i]) + __bfloat162float(down);
            reinterpret_cast<__nv_bfloat16*>(output)[i] = __float2bfloat16(sum);
        }
    }
}

__global__ void gated_merge_bf16_kernel(
    const uint32_t* status,
    const uint16_t* cpu_slice,
    uint16_t* destination,
    uint32_t* token_aborted,
    int value_count)
{
    const uint32_t phase_status = *reinterpret_cast<const volatile uint32_t*>(status);
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (phase_status != 0u)
    {
        if (index == 0) atomicExch(token_aborted, 1u);
        for (int i = index; i < value_count; i += blockDim.x * gridDim.x) destination[i] = 0;
        return;
    }
    for (int i = index; i < value_count; i += blockDim.x * gridDim.x)
        destination[i] = reinterpret_cast<const volatile uint16_t*>(cpu_slice)[i];
}

// Polling fallback for hosts without stream memops: one block spins on the
// mapped done word until done >= generation. There is deliberately no
// timeout exit; a stalled CPU phase is detected by the host liveness
// watchdog, whose abort protocol publishes done and releases this kernel.
__global__ void poll_done_kernel(const uint32_t* done, uint32_t generation)
{
    if (threadIdx.x != 0) return;
    for (;;)
    {
        const uint32_t value = *reinterpret_cast<const volatile uint32_t*>(done);
        if (static_cast<int32_t>(value - generation) >= 0) return;
        __nanosleep(2000);
    }
}

__global__ void publish_ready_kernel(uint32_t* word, uint32_t generation)
{
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(word) = generation;
    __threadfence_system();
}

__global__ void publish_activation_ready_kernel(
    const uint4* source_device,
    uint4* destination_mapped,
    int vector_count,
    uint32_t* ready_word,
    uint32_t generation)
{
    for (int index = threadIdx.x; index < vector_count; index += blockDim.x)
        destination_mapped[index] = source_device[index];
    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(ready_word) = generation;
        __threadfence_system();
    }
}

GLYPHSHELL_EXPORT int glyphshell_gated_consume_bf16_launch(
    const uint32_t* status_device_pointer,
    const uint16_t* cpu_down_device_pointer,
    const uint16_t* residual,
    uint16_t* mlp_down,
    uint16_t* output,
    uint32_t* token_aborted,
    int value_count,
    void* stream)
{
    if (!status_device_pointer || !cpu_down_device_pointer || !residual || !mlp_down || !output || !token_aborted || value_count <= 0)
        return static_cast<int>(cudaErrorInvalidValue);
    const int blocks = (value_count + Threads - 1) / Threads;
    gated_consume_bf16_kernel<<<blocks, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        status_device_pointer, cpu_down_device_pointer, residual, mlp_down, output, token_aborted, value_count);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_gated_consume_bf16_wide_launch(
    const uint32_t* status_device_pointer,
    const uint16_t* cpu_down_device_pointer,
    const uint16_t* residual,
    uint16_t* mlp_down,
    uint16_t* output,
    uint32_t* token_aborted,
    int value_count,
    void* stream)
{
    if (!status_device_pointer || !cpu_down_device_pointer || !residual || !mlp_down || !output || !token_aborted ||
        value_count <= 0 || (reinterpret_cast<uintptr_t>(cpu_down_device_pointer) & 15u) != 0u || (value_count & 7) != 0)
        return static_cast<int>(cudaErrorInvalidValue);
    const int groups = value_count / 8;
    const int blocks = (groups + Threads - 1) / Threads;
    gated_consume_bf16_wide_kernel<<<blocks, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        status_device_pointer, cpu_down_device_pointer, residual, mlp_down, output, token_aborted, value_count);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_gated_merge_bf16_launch(
    const uint32_t* status_device_pointer,
    const uint16_t* cpu_slice_device_pointer,
    uint16_t* destination,
    uint32_t* token_aborted,
    int value_count,
    void* stream)
{
    if (!status_device_pointer || !cpu_slice_device_pointer || !destination || !token_aborted || value_count <= 0)
        return static_cast<int>(cudaErrorInvalidValue);
    const int blocks = (value_count + Threads - 1) / Threads;
    gated_merge_bf16_kernel<<<blocks, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        status_device_pointer, cpu_slice_device_pointer, destination, token_aborted, value_count);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_poll_done_launch(
    const uint32_t* done_device_pointer,
    uint32_t generation,
    void* stream)
{
    if (!done_device_pointer || generation == 0u) return static_cast<int>(cudaErrorInvalidValue);
    poll_done_kernel<<<1, 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(done_device_pointer, generation);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_publish_ready_launch(
    uint32_t* word_device_pointer,
    uint32_t generation,
    void* stream)
{
    if (!word_device_pointer || generation == 0u) return static_cast<int>(cudaErrorInvalidValue);
    publish_ready_kernel<<<1, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(word_device_pointer, generation);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_publish_activation_ready_launch(
    const void* source_device_pointer,
    void* destination_mapped_pointer,
    size_t byte_count,
    uint32_t* ready_word_device_pointer,
    uint32_t generation,
    void* stream)
{
    if (!source_device_pointer || !destination_mapped_pointer || !ready_word_device_pointer || generation == 0u ||
        (reinterpret_cast<uintptr_t>(source_device_pointer) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(destination_mapped_pointer) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(ready_word_device_pointer) & 3u) != 0u ||
        byte_count == 0u || (byte_count & 15u) != 0u || byte_count / 16u > static_cast<size_t>(INT_MAX))
        return static_cast<int>(cudaErrorInvalidValue);
    publish_activation_ready_kernel<<<1, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint4*>(source_device_pointer),
        static_cast<uint4*>(destination_mapped_pointer),
        static_cast<int>(byte_count / 16u),
        ready_word_device_pointer,
        generation);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_rotary_grouped_query_prepare_bf16_launch(
    const uint16_t* query_and_gate,
    const uint16_t* norm_weight,
    uint16_t* query_work,
    int position,
    int query_heads,
    int head_dimension,
    int rotary_dimension,
    float rope_theta,
    float epsilon,
    void* stream)
{
    return static_cast<int>(launch_rotary_grouped_query_prepare_bf16(
        query_and_gate, norm_weight, query_work, position, query_heads,
        head_dimension, rotary_dimension, rope_theta, epsilon,
        reinterpret_cast<cudaStream_t>(stream)));
}

GLYPHSHELL_EXPORT int glyphshell_rotary_grouped_key_value_append_bf16_launch(
    const uint16_t* key,
    const uint16_t* value,
    const uint16_t* key_norm_weight,
    uint16_t* key_cache,
    uint16_t* value_cache,
    int position,
    int maximum_context_tokens,
    int key_value_heads,
    int head_dimension,
    int rotary_dimension,
    float rope_theta,
    float epsilon,
    void* stream)
{
    return static_cast<int>(launch_rotary_grouped_key_value_append_bf16(
        key, value, key_norm_weight, key_cache, value_cache, position,
        maximum_context_tokens, key_value_heads, head_dimension,
        rotary_dimension, rope_theta, epsilon,
        reinterpret_cast<cudaStream_t>(stream)));
}

// Logical position determines RoPE; the admitted page mapping independently
// determines the physical token slot. Keep the original contiguous ABI above.
GLYPHSHELL_EXPORT int glyphshell_rotary_grouped_key_value_append_mapped_bf16_launch(
    const uint16_t* key, const uint16_t* value, const uint16_t* key_norm_weight,
    uint16_t* key_cache, uint16_t* value_cache, int position, int maximum_context_tokens,
    int cache_position, int maximum_cache_tokens, int key_value_heads, int head_dimension,
    int rotary_dimension, float rope_theta, float epsilon, void* stream)
{
    return static_cast<int>(launch_rotary_grouped_key_value_append_mapped_bf16(
        key, value, key_norm_weight, key_cache, value_cache, position, maximum_context_tokens,
        cache_position, maximum_cache_tokens, key_value_heads, head_dimension,
        rotary_dimension, rope_theta, epsilon, reinterpret_cast<cudaStream_t>(stream)));
}

// Fixed device metadata addresses make token position and physical KV mapping
// replay inputs rather than values frozen into a CUDA graph's kernel arguments.
GLYPHSHELL_EXPORT int glyphshell_rotary_grouped_query_metadata_checked_bf16_launch(
    const uint16_t* query_and_gate, const uint16_t* norm_weight, uint16_t* query_work,
    const int* position_address, int* request_index, int maximum_context_tokens, int query_heads,
    int head_dimension, int rotary_dimension, float rope_theta, float epsilon, void* stream)
{
    if (!query_and_gate || !norm_weight || !query_work || !position_address || !request_index || maximum_context_tokens <= 0 ||
        query_heads <= 0 || head_dimension <= 0 || head_dimension > 256 || rotary_dimension <= 0 ||
        rotary_dimension > head_dimension || (rotary_dimension & 1) || !isfinite(rope_theta) ||
        rope_theta <= 1.0f || !isfinite(epsilon) || epsilon <= 0.0f)
        return static_cast<int>(cudaErrorInvalidValue);
    rotary_grouped_query_bf16_kernel<true><<<query_heads, Threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        query_and_gate, norm_weight, query_work, 0, query_heads, head_dimension, rotary_dimension,
        rope_theta, epsilon, position_address, maximum_context_tokens, request_index);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_rotary_grouped_key_value_metadata_checked_bf16_launch(
    const uint16_t* key, const uint16_t* value, const uint16_t* norm_weight,
    uint16_t* key_cache, uint16_t* value_cache, uint16_t* current_key,
    const int* position_address, const int* page_table, int* request_index, int maximum_context_tokens,
    int physical_page_count, int block_tokens, int key_value_heads, int head_dimension,
    int rotary_dimension, float rope_theta, float epsilon, void* stream)
{
    if (!key || !value || !norm_weight || !key_cache || !value_cache || !current_key ||
        !position_address || !page_table || !request_index || maximum_context_tokens <= 0 || physical_page_count <= 0 ||
        block_tokens <= 0 || maximum_context_tokens % block_tokens != 0 ||
        static_cast<int64_t>(physical_page_count) * block_tokens > INT_MAX || key_value_heads <= 0 ||
        head_dimension <= 0 || head_dimension > 256 || static_cast<int64_t>(key_value_heads) * head_dimension > INT_MAX ||
        rotary_dimension <= 0 || rotary_dimension > head_dimension || (rotary_dimension & 1) ||
        !isfinite(rope_theta) || rope_theta <= 1.0f || !isfinite(epsilon) || epsilon <= 0.0f)
        return static_cast<int>(cudaErrorInvalidValue);
    cudaStream_t cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    rotary_grouped_key_bf16_kernel<true><<<key_value_heads, Threads, 0, cuda_stream>>>(
        key, norm_weight, key_cache, 0, 0, key_value_heads, head_dimension, rotary_dimension,
        rope_theta, epsilon, current_key, position_address, page_table, maximum_context_tokens,
        physical_page_count, block_tokens, request_index);
    cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess) return static_cast<int>(result);
    const int count = key_value_heads * head_dimension;
    const int blocks = static_cast<int>((static_cast<int64_t>(count) + Threads - 1) / Threads);
    append_grouped_value_metadata_bf16_kernel<<<blocks, Threads, 0, cuda_stream>>>(
        value, value_cache, position_address, page_table, maximum_context_tokens, physical_page_count, block_tokens, count);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_sigmoid_attention_gate_bf16_launch(
    const uint16_t* query_and_gate,
    const uint16_t* attended,
    uint16_t* output,
    int query_heads,
    int head_dimension,
    void* stream)
{
    return static_cast<int>(launch_sigmoid_attention_gate_bf16(
        query_and_gate, attended, output, query_heads, head_dimension,
        reinterpret_cast<cudaStream_t>(stream)));
}

GLYPHSHELL_EXPORT int glyphshell_qwen35_gqa_decode_bf16_launch(
    const uint16_t* query_gate,
    const uint16_t* key,
    const uint16_t* value,
    const uint16_t* query_norm_weight,
    const uint16_t* key_norm_weight,
    uint16_t* key_cache,
    uint16_t* value_cache,
    uint16_t* query_work,
    float* score_work,
    uint16_t* output,
    int position,
    int maximum_context_tokens,
    int query_heads,
    int key_value_heads,
    int head_dimension,
    int rotary_dimension,
    float rope_theta,
    float epsilon,
    void* stream)
{
    return static_cast<int>(launch_dense_gated_grouped_query_decode_bf16(
        query_gate, key, value, query_norm_weight, key_norm_weight,
        key_cache, value_cache, query_work, score_work, output,
        position, maximum_context_tokens, query_heads, key_value_heads,
        head_dimension, rotary_dimension, rope_theta, epsilon,
        reinterpret_cast<cudaStream_t>(stream)));
}

GLYPHSHELL_EXPORT int glyphshell_grouped_qgemv_bf16_launch(
    const uint8_t* device_weights,
    const uint16_t* device_input,
    void* device_output,
    int rows,
    int columns,
    int bits,
    int group_size,
    int output_precision,
    void* stream)
{
    return static_cast<int>(launch(device_weights, device_input, device_output, rows, columns,
        bits, group_size, output_precision, reinterpret_cast<cudaStream_t>(stream)));
}

// Public geometry of the grouped batch entry point in this loaded image.
GLYPHSHELL_EXPORT int glyphshell_grouped_qgemm_bf16_geometry_v1(int* token_tile, int* maximum_tokens)
{
    if (!token_tile || !maximum_tokens) return static_cast<int>(cudaErrorInvalidValue);
    *token_tile = BatchTokenTile;
    *maximum_tokens = MaximumBatchTokens;
    return 0;
}

GLYPHSHELL_EXPORT int glyphshell_grouped_qgemm_bf16_split2_geometry_v1(
    int* token_tile, int* maximum_tokens, int* reduction_splits, int* workspace_bytes_per_output)
{
    if (!token_tile || !maximum_tokens || !reduction_splits || !workspace_bytes_per_output)
        return static_cast<int>(cudaErrorInvalidValue);
    *token_tile = BatchTokenTile;
    *maximum_tokens = MaximumBatchTokens;
    *reduction_splits = BatchReductionSplits;
    *workspace_bytes_per_output = BatchReductionSlots * sizeof(float);
    return 0;
}

static bool qgemm_extent(size_t count, size_t stride, size_t& bytes)
{
    if (!stride || count > SIZE_MAX / stride) return false;
    bytes = count * stride;
    return true;
}

// Q4/group64. The caller owns disjoint operands and FP32 workspace [token,row,slot] through
// the stream fence. launches_attempted is a separate writable host int. On a CUDA failure
// either launch can already have effects. A nonzero count requires draining before reuse.
GLYPHSHELL_EXPORT int glyphshell_grouped_qgemm_bf16_split2_launch(
    const uint8_t* weights, const uint16_t* input, void* output,
    int rows, int columns, int token_count, int output_precision,
    void* workspace, size_t workspace_bytes, void* stream, int* launches_attempted)
{
    if (!launches_attempted || reinterpret_cast<uintptr_t>(launches_attempted) % alignof(int))
        return static_cast<int>(cudaErrorInvalidValue);
    *launches_attempted = 0;
    if (!weights || !input || !output || !workspace || rows <= 0 || columns < 64 * BatchReductionSlots ||
        columns % (64 * BatchReductionSplits) != 0 || token_count <= 0 || token_count > MaximumBatchTokens ||
        (output_precision != 0 && output_precision != 1))
        return static_cast<int>(cudaErrorInvalidValue);

    const size_t output_element_bytes = output_precision == 0 ? sizeof(float) : sizeof(uint16_t);
    const size_t weight_stride = row_bytes(columns, 4, 64);
    size_t weight_bytes, input_bytes, outputs, output_bytes, required_workspace;
    if (!qgemm_extent(rows, weight_stride, weight_bytes) ||
        !qgemm_extent(token_count, static_cast<size_t>(columns) * sizeof(uint16_t), input_bytes) ||
        !qgemm_extent(token_count, rows, outputs) || !qgemm_extent(outputs, output_element_bytes, output_bytes) ||
        !qgemm_extent(outputs, BatchReductionSlots * sizeof(float), required_workspace) ||
        workspace_bytes < required_workspace || workspace_bytes % sizeof(float) != 0 ||
        reinterpret_cast<uintptr_t>(input) % alignof(__nv_bfloat162) != 0 ||
        reinterpret_cast<uintptr_t>(output) % output_element_bytes != 0 ||
        reinterpret_cast<uintptr_t>(workspace) % alignof(float) != 0 ||
        exact_layer_overlap(weights, weight_bytes, input, input_bytes) ||
        exact_layer_overlap(weights, weight_bytes, output, output_bytes) ||
        exact_layer_overlap(input, input_bytes, output, output_bytes) ||
        exact_layer_overlap(workspace, workspace_bytes, weights, weight_bytes) ||
        exact_layer_overlap(workspace, workspace_bytes, input, input_bytes) ||
        exact_layer_overlap(workspace, workspace_bytes, output, output_bytes))
        return static_cast<int>(cudaErrorInvalidValue);

    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const dim3 partial_grid(rows, (token_count + BatchTokenTile - 1) / BatchTokenTile, BatchReductionSplits);
    constexpr int partial_threads = BatchThreads / BatchReductionSplits;
    *launches_attempted = 1;
    if (token_count % BatchTokenTile == 0)
        grouped_qgemm_group64_kernel<4, false, BatchTokenTile, BatchGroupLanes, true, true>
            <<<partial_grid, partial_threads, 0, cuda_stream>>>(weights, input, workspace, rows, columns, token_count, weight_stride);
    else
        grouped_qgemm_group64_kernel<4, false, BatchTokenTile, BatchGroupLanes, false, true>
            <<<partial_grid, partial_threads, 0, cuda_stream>>>(weights, input, workspace, rows, columns, token_count, weight_stride);
    const cudaError_t partial_status = cudaGetLastError();
    if (partial_status != cudaSuccess) return static_cast<int>(partial_status);

    const dim3 reduction_grid((rows - 1) / BatchReductionWarps + 1, token_count);
    const float* partials = static_cast<const float*>(workspace);
    *launches_attempted = 2;
    if (output_precision == 1)
        grouped_qgemm_split2_reduce<true><<<reduction_grid, BatchReductionWarps * 32, 0, cuda_stream>>>(partials, output, rows);
    else
        grouped_qgemm_split2_reduce<false><<<reduction_grid, BatchReductionWarps * 32, 0, cuda_stream>>>(partials, output, rows);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_grouped_qgemm_bf16_launch(
    const uint8_t* weights, const uint16_t* input, void* output,
    int rows, int columns, int token_count, int bits, int output_precision, void* stream)
{
    if (!weights || !input || !output || rows <= 0 || columns <= 0 || columns % 64 != 0 ||
        token_count <= 0 || token_count > MaximumBatchTokens || (bits != 4 && bits != 5) ||
        (output_precision != 0 && output_precision != 1))
        return static_cast<int>(cudaErrorInvalidValue);
    const dim3 grid(rows, (token_count + BatchTokenTile - 1) / BatchTokenTile);
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    const size_t bytes = static_cast<size_t>(columns / 64) * (2 + 8 * bits);
    // FullTile is cost-qualified only for these exact 256-token shapes.
    // Q4 down, attention projections and unmeasured counts stay guarded.
    const bool full_tile = token_count == 256 &&
        ((rows == 17408 && columns == 5120) || (bits == 5 && rows == 5120 && columns == 17408));
    if (full_tile)
    {
        if (bits == 4 && output_precision == 1)
            grouped_qgemm_group64_kernel<4, true, BatchTokenTile, BatchGroupLanes, true><<<grid, BatchThreads, 0, cuda_stream>>>(weights, input, output, rows, columns, token_count, bytes);
        else if (bits == 4)
            grouped_qgemm_group64_kernel<4, false, BatchTokenTile, BatchGroupLanes, true><<<grid, BatchThreads, 0, cuda_stream>>>(weights, input, output, rows, columns, token_count, bytes);
        else if (output_precision == 1)
            grouped_qgemm_group64_kernel<5, true, BatchTokenTile, BatchGroupLanes, true><<<grid, BatchThreads, 0, cuda_stream>>>(weights, input, output, rows, columns, token_count, bytes);
        else
            grouped_qgemm_group64_kernel<5, false, BatchTokenTile, BatchGroupLanes, true><<<grid, BatchThreads, 0, cuda_stream>>>(weights, input, output, rows, columns, token_count, bytes);
    }
    else if (bits == 4 && output_precision == 1)
        grouped_qgemm_group64_kernel<4, true><<<grid, BatchThreads, 0, cuda_stream>>>(weights, input, output, rows, columns, token_count, bytes);
    else if (bits == 4)
        grouped_qgemm_group64_kernel<4, false><<<grid, BatchThreads, 0, cuda_stream>>>(weights, input, output, rows, columns, token_count, bytes);
    else if (output_precision == 1)
        grouped_qgemm_group64_kernel<5, true><<<grid, BatchThreads, 0, cuda_stream>>>(weights, input, output, rows, columns, token_count, bytes);
    else
        grouped_qgemm_group64_kernel<5, false><<<grid, BatchThreads, 0, cuda_stream>>>(weights, input, output, rows, columns, token_count, bytes);
    return static_cast<int>(cudaGetLastError());
}

GLYPHSHELL_EXPORT int glyphshell_matmul_nbits_fp16_launch(
    const uint16_t* device_input,
    const uint8_t* device_packed_weights,
    const uint16_t* device_scales,
    uint16_t* device_output,
    int token_count,
    int rows,
    int columns,
    int block_size,
    void* stream)
{
    return static_cast<int>(launch_matmul_nbits_fp16(
        device_input, device_packed_weights, device_scales, device_output,
        token_count, rows, columns, block_size, reinterpret_cast<cudaStream_t>(stream)));
}

GLYPHSHELL_EXPORT int glyphshell_grouped_qgemv_bf16_host(
    const uint8_t* host_weights,
    size_t weight_bytes,
    const uint16_t* host_input,
    int input_values,
    float* host_output,
    int output_values,
    int rows,
    int columns,
    int bits,
    int group_size,
    int output_precision)
{
    if (!host_weights || !host_input || !host_output || input_values != columns ||
        output_values < rows || !valid_geometry(rows, columns, bits, group_size))
        return static_cast<int>(cudaErrorInvalidValue);
    const size_t expected_weight_bytes = static_cast<size_t>(rows) * row_bytes(columns, bits, group_size);
    if (weight_bytes < expected_weight_bytes) return static_cast<int>(cudaErrorInvalidValue);

    uint8_t* device_weights = nullptr;
    uint16_t* device_input = nullptr;
    void* device_output = nullptr;
    const size_t output_bytes = output_precision == 0
        ? static_cast<size_t>(rows) * sizeof(float)
        : static_cast<size_t>(rows) * sizeof(uint16_t);
    cudaError_t status = cudaMalloc(&device_weights, expected_weight_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_input, static_cast<size_t>(columns) * sizeof(uint16_t));
    if (status == cudaSuccess) status = cudaMalloc(&device_output, output_bytes);
    if (status == cudaSuccess) status = cudaMemcpy(device_weights, host_weights, expected_weight_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_input, host_input,
        static_cast<size_t>(columns) * sizeof(uint16_t), cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = launch(device_weights, device_input, device_output, rows,
        columns, bits, group_size, output_precision, nullptr);
    if (status == cudaSuccess) status = cudaDeviceSynchronize();
    if (status == cudaSuccess && output_precision == 0)
        status = cudaMemcpy(host_output, device_output, static_cast<size_t>(rows) * sizeof(float), cudaMemcpyDeviceToHost);
    if (status == cudaSuccess && output_precision == 1)
    {
        uint16_t* encoded = new (std::nothrow) uint16_t[rows];
        if (!encoded)
            status = cudaErrorMemoryAllocation;
        else
        {
            status = cudaMemcpy(encoded, device_output, static_cast<size_t>(rows) * sizeof(uint16_t), cudaMemcpyDeviceToHost);
            if (status == cudaSuccess)
            {
                for (int index = 0; index < rows; ++index)
                {
                    const uint32_t bits32 = static_cast<uint32_t>(encoded[index]) << 16;
                    float value;
                    memcpy(&value, &bits32, sizeof(value));
                    host_output[index] = value;
                }
            }
            delete[] encoded;
        }
    }
    if (device_output) cudaFree(device_output);
    if (device_input) cudaFree(device_input);
    if (device_weights) cudaFree(device_weights);
    return static_cast<int>(status);
}

GLYPHSHELL_EXPORT int glyphshell_gated_delta_net_recurrent_bf16_launch(
    const uint16_t* device_query,
    const uint16_t* device_key,
    const uint16_t* device_value,
    const uint16_t* device_a,
    const uint16_t* device_b,
    const float* device_a_log,
    const float* device_dt_bias,
    float* device_state,
    void* device_output,
    int token_count,
    int key_head_count,
    int value_head_count,
    int key_dimension,
    int value_dimension,
    int output_precision,
    void* stream)
{
    return static_cast<int>(launch_gated_delta_net_recurrent(
        device_query, device_key, device_value, device_a, device_b, device_a_log,
        device_dt_bias, device_state, device_output, token_count, key_head_count,
        value_head_count, key_dimension, value_dimension, output_precision,
        key_head_count * key_dimension, key_head_count * key_dimension,
        value_head_count * value_dimension,
        reinterpret_cast<cudaStream_t>(stream)));
}

GLYPHSHELL_EXPORT int glyphshell_gated_delta_net_recurrent_packed_qkv_bf16_launch(
    const uint16_t* device_packed_qkv,
    const uint16_t* device_a,
    const uint16_t* device_b,
    const float* device_a_log,
    const float* device_dt_bias,
    float* device_state,
    void* device_output,
    int token_count,
    int key_head_count,
    int value_head_count,
    int key_dimension,
    int value_dimension,
    int output_precision,
    void* stream)
{
    if (!device_packed_qkv ||
        !valid_gated_delta_net_geometry(token_count, key_head_count, value_head_count,
            key_dimension, value_dimension, output_precision))
        return static_cast<int>(cudaErrorInvalidValue);
    const size_t query_key_values = static_cast<size_t>(key_head_count) * key_dimension;
    const size_t packed_stride = 2 * query_key_values +
        static_cast<size_t>(value_head_count) * value_dimension;
    if (packed_stride > INT_MAX) return static_cast<int>(cudaErrorInvalidValue);
    // The existing recurrence reads token-major Q, K, V directly from the
    // convolution output, with the same arithmetic and state update order.
    return static_cast<int>(launch_gated_delta_net_recurrent(
        device_packed_qkv, device_packed_qkv + query_key_values,
        device_packed_qkv + 2 * query_key_values, device_a, device_b, device_a_log,
        device_dt_bias, device_state, device_output, token_count, key_head_count,
        value_head_count, key_dimension, value_dimension, output_precision,
        static_cast<int>(packed_stride), static_cast<int>(packed_stride),
        static_cast<int>(packed_stride), reinterpret_cast<cudaStream_t>(stream)));
}

GLYPHSHELL_EXPORT int glyphshell_gated_delta_net_recurrent_bf16_host(
    const uint16_t* host_query,
    int query_values,
    const uint16_t* host_key,
    int key_values,
    const uint16_t* host_value,
    int value_values,
    const uint16_t* host_a,
    int a_values,
    const uint16_t* host_b,
    int b_values,
    const float* host_a_log,
    const float* host_dt_bias,
    float* host_state,
    int state_values,
    float* host_output,
    int output_values,
    int token_count,
    int key_head_count,
    int value_head_count,
    int key_dimension,
    int value_dimension,
    int output_precision)
{
    if (!host_query || !host_key || !host_value || !host_a || !host_b ||
        !host_a_log || !host_dt_bias || !host_state || !host_output ||
        !valid_gated_delta_net_geometry(token_count, key_head_count, value_head_count,
            key_dimension, value_dimension, output_precision))
        return static_cast<int>(cudaErrorInvalidValue);
    const int expected_query_values = token_count * key_head_count * key_dimension;
    const int expected_value_values = token_count * value_head_count * value_dimension;
    const int expected_gate_values = token_count * value_head_count;
    const int expected_state_values = value_head_count * value_dimension * key_dimension;
    if (query_values != expected_query_values || key_values != expected_query_values ||
        value_values != expected_value_values || a_values != expected_gate_values ||
        b_values != expected_gate_values || state_values != expected_state_values ||
        output_values < expected_value_values)
        return static_cast<int>(cudaErrorInvalidValue);

    uint16_t* device_query = nullptr;
    uint16_t* device_key = nullptr;
    uint16_t* device_value = nullptr;
    uint16_t* device_a = nullptr;
    uint16_t* device_b = nullptr;
    float* device_a_log = nullptr;
    float* device_dt_bias = nullptr;
    float* device_state = nullptr;
    void* device_output = nullptr;
    const size_t query_bytes = static_cast<size_t>(expected_query_values) * sizeof(uint16_t);
    const size_t value_bytes = static_cast<size_t>(expected_value_values) * sizeof(uint16_t);
    const size_t gate_bytes = static_cast<size_t>(expected_gate_values) * sizeof(uint16_t);
    const size_t head_bytes = static_cast<size_t>(value_head_count) * sizeof(float);
    const size_t state_bytes = static_cast<size_t>(expected_state_values) * sizeof(float);
    const size_t output_bytes = output_precision == 0
        ? static_cast<size_t>(expected_value_values) * sizeof(float)
        : static_cast<size_t>(expected_value_values) * sizeof(uint16_t);
    cudaError_t status = cudaMalloc(&device_query, query_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_key, query_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_value, value_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_a, gate_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_b, gate_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_a_log, head_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_dt_bias, head_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_state, state_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_output, output_bytes);
    if (status == cudaSuccess) status = cudaMemcpy(device_query, host_query, query_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_key, host_key, query_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_value, host_value, value_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_a, host_a, gate_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_b, host_b, gate_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_a_log, host_a_log, head_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_dt_bias, host_dt_bias, head_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_state, host_state, state_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = launch_gated_delta_net_recurrent(
        device_query, device_key, device_value, device_a, device_b, device_a_log,
        device_dt_bias, device_state, device_output, token_count, key_head_count,
        value_head_count, key_dimension, value_dimension, output_precision,
        key_head_count * key_dimension, key_head_count * key_dimension,
        value_head_count * value_dimension, nullptr);
    if (status == cudaSuccess) status = cudaDeviceSynchronize();
    if (status == cudaSuccess) status = cudaMemcpy(host_state, device_state, state_bytes, cudaMemcpyDeviceToHost);
    if (status == cudaSuccess && output_precision == 0)
        status = cudaMemcpy(host_output, device_output,
            static_cast<size_t>(expected_value_values) * sizeof(float), cudaMemcpyDeviceToHost);
    if (status == cudaSuccess && output_precision == 1)
    {
        uint16_t* encoded = new (std::nothrow) uint16_t[expected_value_values];
        if (!encoded)
            status = cudaErrorMemoryAllocation;
        else
        {
            status = cudaMemcpy(encoded, device_output,
                static_cast<size_t>(expected_value_values) * sizeof(uint16_t), cudaMemcpyDeviceToHost);
            if (status == cudaSuccess)
            {
                for (int index = 0; index < expected_value_values; ++index)
                {
                    const uint32_t bits32 = static_cast<uint32_t>(encoded[index]) << 16;
                    memcpy(&host_output[index], &bits32, sizeof(float));
                }
            }
            delete[] encoded;
        }
    }
    if (device_output) cudaFree(device_output);
    if (device_state) cudaFree(device_state);
    if (device_dt_bias) cudaFree(device_dt_bias);
    if (device_a_log) cudaFree(device_a_log);
    if (device_b) cudaFree(device_b);
    if (device_a) cudaFree(device_a);
    if (device_value) cudaFree(device_value);
    if (device_key) cudaFree(device_key);
    if (device_query) cudaFree(device_query);
    return static_cast<int>(status);
}

GLYPHSHELL_EXPORT int glyphshell_causal_depthwise_conv_silu_bf16_launch(
    const uint16_t* device_input,
    const uint16_t* device_weight,
    uint16_t* device_state,
    uint16_t* device_output,
    int token_count,
    int channel_count,
    int kernel_width,
    void* stream)
{
    return static_cast<int>(launch_causal_depthwise_conv_silu(
        device_input, device_weight, device_state, device_output,
        token_count, channel_count, kernel_width, reinterpret_cast<cudaStream_t>(stream)));
}

GLYPHSHELL_EXPORT int glyphshell_causal_depthwise_conv_silu_bf16_host(
    const uint16_t* host_input,
    int input_values,
    const uint16_t* host_weight,
    int weight_values,
    uint16_t* host_state,
    int state_values,
    float* host_output,
    int output_values,
    int token_count,
    int channel_count,
    int kernel_width)
{
    const int expected_input_values = token_count * channel_count;
    const int expected_state_values = channel_count * kernel_width;
    if (!host_input || !host_weight || !host_state || !host_output || token_count <= 0 ||
        channel_count <= 0 || kernel_width < 2 || kernel_width > 8 ||
        input_values != expected_input_values || weight_values != expected_state_values ||
        state_values != expected_state_values || output_values < expected_input_values)
        return static_cast<int>(cudaErrorInvalidValue);

    uint16_t* device_input = nullptr;
    uint16_t* device_weight = nullptr;
    uint16_t* device_state = nullptr;
    uint16_t* device_output = nullptr;
    const size_t input_bytes = static_cast<size_t>(expected_input_values) * sizeof(uint16_t);
    const size_t state_bytes = static_cast<size_t>(expected_state_values) * sizeof(uint16_t);
    cudaError_t status = cudaMalloc(&device_input, input_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_weight, state_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_state, state_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_output, input_bytes);
    if (status == cudaSuccess) status = cudaMemcpy(device_input, host_input, input_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_weight, host_weight, state_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_state, host_state, state_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = launch_causal_depthwise_conv_silu(
        device_input, device_weight, device_state, device_output,
        token_count, channel_count, kernel_width, nullptr);
    if (status == cudaSuccess) status = cudaDeviceSynchronize();
    if (status == cudaSuccess) status = cudaMemcpy(host_state, device_state, state_bytes, cudaMemcpyDeviceToHost);
    uint16_t* encoded = nullptr;
    if (status == cudaSuccess)
    {
        encoded = new (std::nothrow) uint16_t[expected_input_values];
        if (!encoded)
            status = cudaErrorMemoryAllocation;
        else
            status = cudaMemcpy(encoded, device_output, input_bytes, cudaMemcpyDeviceToHost);
    }
    if (status == cudaSuccess)
    {
        for (int index = 0; index < expected_input_values; ++index)
        {
            const uint32_t bits32 = static_cast<uint32_t>(encoded[index]) << 16;
            memcpy(&host_output[index], &bits32, sizeof(float));
        }
    }
    delete[] encoded;
    if (device_output) cudaFree(device_output);
    if (device_state) cudaFree(device_state);
    if (device_weight) cudaFree(device_weight);
    if (device_input) cudaFree(device_input);
    return static_cast<int>(status);
}

// Optional diagnostic only: the production SiLU entry points keep their output
// specialization. Host buffers are published only after readback and cleanup.
GLYPHSHELL_EXPORT int glyphshell_causal_depthwise_conv_preactivation_f32_host(
    const uint16_t* host_input,
    int input_values,
    const uint16_t* host_weight,
    int weight_values,
    uint16_t* host_history,
    int history_values,
    float* host_output,
    int output_values,
    int token_count,
    int channel_count,
    int kernel_width,
    int accepted_tokens)
{
    if (token_count <= 0 || channel_count <= 0 || kernel_width < 2 || kernel_width > 8 ||
        accepted_tokens < 0 || accepted_tokens > token_count || input_values < 0 ||
        weight_values < 0 || history_values < 0 || output_values < 0)
        return static_cast<int>(cudaErrorInvalidValue);
    const uint64_t expected_input = static_cast<uint64_t>(token_count) * channel_count;
    const uint64_t expected_history = static_cast<uint64_t>(channel_count) * kernel_width;
    const uint64_t accepted_values = static_cast<uint64_t>(accepted_tokens) * channel_count;
    if (expected_input > INT_MAX || expected_history > INT_MAX ||
        static_cast<uint64_t>(input_values) != expected_input ||
        static_cast<uint64_t>(weight_values) != expected_history ||
        static_cast<uint64_t>(history_values) != expected_history ||
        static_cast<uint64_t>(output_values) < accepted_values ||
        expected_input > SIZE_MAX / sizeof(uint16_t) || expected_history > SIZE_MAX / sizeof(uint16_t) ||
        static_cast<uint64_t>(output_values) > SIZE_MAX / sizeof(float))
        return static_cast<int>(cudaErrorInvalidValue);

    const size_t input_bytes = static_cast<size_t>(expected_input) * sizeof(uint16_t);
    const size_t history_bytes = static_cast<size_t>(expected_history) * sizeof(uint16_t);
    const size_t output_bytes = static_cast<size_t>(output_values) * sizeof(float);
    const size_t accepted_input_bytes = static_cast<size_t>(accepted_values) * sizeof(uint16_t);
    const size_t accepted_output_bytes = static_cast<size_t>(accepted_values) * sizeof(float);
    const auto valid_range = [](const void* pointer, size_t bytes)
    {
        const uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
        return bytes == 0 || (address != 0 && bytes <= UINTPTR_MAX - address);
    };
    if (!valid_range(host_input, input_bytes) || !valid_range(host_weight, history_bytes) ||
        !valid_range(host_history, history_bytes) || !valid_range(host_output, output_bytes))
        return static_cast<int>(cudaErrorInvalidValue);
    if (accepted_tokens == 0) return static_cast<int>(cudaSuccess);

    const auto overlaps = [](const void* left, size_t left_bytes, const void* right, size_t right_bytes)
    {
        const uintptr_t left_start = reinterpret_cast<uintptr_t>(left);
        const uintptr_t right_start = reinterpret_cast<uintptr_t>(right);
        return left_bytes != 0 && right_bytes != 0 &&
            left_start < right_start + right_bytes && right_start < left_start + left_bytes;
    };
    if (overlaps(host_history, history_bytes, host_input, input_bytes) ||
        overlaps(host_history, history_bytes, host_weight, history_bytes) ||
        overlaps(host_history, history_bytes, host_output, output_bytes) ||
        overlaps(host_output, accepted_output_bytes, host_input, input_bytes) ||
        overlaps(host_output, accepted_output_bytes, host_weight, history_bytes))
        return static_cast<int>(cudaErrorInvalidValue);

    uint16_t* readback_history = new (std::nothrow) uint16_t[static_cast<size_t>(expected_history)];
    float* readback_output = new (std::nothrow) float[static_cast<size_t>(accepted_values)];
    uint16_t* device_input = nullptr;
    uint16_t* device_weight = nullptr;
    uint16_t* device_history = nullptr;
    float* device_output = nullptr;
    cudaError_t status = readback_history && readback_output ? cudaSuccess : cudaErrorMemoryAllocation;
    if (status == cudaSuccess) status = cudaMalloc(&device_input, accepted_input_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_weight, history_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_history, history_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_output, accepted_output_bytes);
    if (status == cudaSuccess) status = cudaMemcpy(device_input, host_input, accepted_input_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_weight, host_weight, history_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_history, host_history, history_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess)
    {
        const int blocks = static_cast<int>((static_cast<uint64_t>(channel_count) + Threads - 1) / Threads);
        causal_depthwise_conv_silu_kernel<true><<<blocks, Threads>>>(
            device_input, device_weight, device_history, device_output,
            accepted_tokens, channel_count, kernel_width);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) status = cudaDeviceSynchronize();
    if (status == cudaSuccess) status = cudaMemcpy(readback_history, device_history, history_bytes, cudaMemcpyDeviceToHost);
    if (status == cudaSuccess) status = cudaMemcpy(readback_output, device_output, accepted_output_bytes, cudaMemcpyDeviceToHost);
    const auto release = [&status](void* pointer)
    {
        if (!pointer) return;
        const cudaError_t released = cudaFree(pointer);
        if (status == cudaSuccess) status = released;
    };
    release(device_output);
    release(device_history);
    release(device_weight);
    release(device_input);
    if (status == cudaSuccess)
    {
        memcpy(host_history, readback_history, history_bytes);
        memcpy(host_output, readback_output, accepted_output_bytes);
    }
    delete[] readback_output;
    delete[] readback_history;
    return static_cast<int>(status);
}

GLYPHSHELL_EXPORT int glyphshell_qwen35_deltanet_core_bf16_host(
    const uint16_t* host_mixed_qkv,
    int mixed_qkv_values,
    const uint16_t* host_conv_weight,
    int conv_weight_values,
    uint16_t* host_conv_state,
    int conv_state_values,
    const uint16_t* host_a,
    int a_values,
    const uint16_t* host_b,
    int b_values,
    const float* host_a_log,
    const float* host_dt_bias,
    float* host_recurrent_state,
    int recurrent_state_values,
    float* host_output,
    int output_values,
    int token_count,
    int key_head_count,
    int value_head_count,
    int key_dimension,
    int value_dimension,
    int kernel_width,
    int output_precision)
{
    const int key_values_per_token = key_head_count * key_dimension;
    const int value_values_per_token = value_head_count * value_dimension;
    const int channels = 2 * key_values_per_token + value_values_per_token;
    const int expected_mixed_values = token_count * channels;
    const int expected_conv_values = channels * kernel_width;
    const int expected_gate_values = token_count * value_head_count;
    const int expected_recurrent_values = value_head_count * value_dimension * key_dimension;
    const int expected_output_values = token_count * value_values_per_token;
    if (!host_mixed_qkv || !host_conv_weight || !host_conv_state || !host_a || !host_b ||
        !host_a_log || !host_dt_bias || !host_recurrent_state || !host_output ||
        !valid_gated_delta_net_geometry(token_count, key_head_count, value_head_count,
            key_dimension, value_dimension, output_precision) || kernel_width < 2 || kernel_width > 8 ||
        mixed_qkv_values != expected_mixed_values || conv_weight_values != expected_conv_values ||
        conv_state_values != expected_conv_values || a_values != expected_gate_values ||
        b_values != expected_gate_values || recurrent_state_values != expected_recurrent_values ||
        output_values < expected_output_values)
        return static_cast<int>(cudaErrorInvalidValue);

    uint16_t* device_mixed_qkv = nullptr;
    uint16_t* device_conv_weight = nullptr;
    uint16_t* device_conv_state = nullptr;
    uint16_t* device_conv_output = nullptr;
    uint16_t* device_a = nullptr;
    uint16_t* device_b = nullptr;
    float* device_a_log = nullptr;
    float* device_dt_bias = nullptr;
    float* device_recurrent_state = nullptr;
    void* device_output = nullptr;
    const size_t mixed_bytes = static_cast<size_t>(expected_mixed_values) * sizeof(uint16_t);
    const size_t conv_bytes = static_cast<size_t>(expected_conv_values) * sizeof(uint16_t);
    const size_t gate_bytes = static_cast<size_t>(expected_gate_values) * sizeof(uint16_t);
    const size_t head_bytes = static_cast<size_t>(value_head_count) * sizeof(float);
    const size_t recurrent_bytes = static_cast<size_t>(expected_recurrent_values) * sizeof(float);
    const size_t output_bytes = output_precision == 0
        ? static_cast<size_t>(expected_output_values) * sizeof(float)
        : static_cast<size_t>(expected_output_values) * sizeof(uint16_t);
    cudaError_t status = cudaMalloc(&device_mixed_qkv, mixed_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_conv_weight, conv_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_conv_state, conv_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_conv_output, mixed_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_a, gate_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_b, gate_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_a_log, head_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_dt_bias, head_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_recurrent_state, recurrent_bytes);
    if (status == cudaSuccess) status = cudaMalloc(&device_output, output_bytes);
    if (status == cudaSuccess) status = cudaMemcpy(device_mixed_qkv, host_mixed_qkv, mixed_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_conv_weight, host_conv_weight, conv_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_conv_state, host_conv_state, conv_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_a, host_a, gate_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_b, host_b, gate_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_a_log, host_a_log, head_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_dt_bias, host_dt_bias, head_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = cudaMemcpy(device_recurrent_state, host_recurrent_state, recurrent_bytes, cudaMemcpyHostToDevice);
    if (status == cudaSuccess) status = launch_causal_depthwise_conv_silu(
        device_mixed_qkv, device_conv_weight, device_conv_state, device_conv_output,
        token_count, channels, kernel_width, nullptr);
    if (status == cudaSuccess) status = launch_gated_delta_net_recurrent(
        device_conv_output,
        device_conv_output + key_values_per_token,
        device_conv_output + 2 * key_values_per_token,
        device_a, device_b, device_a_log, device_dt_bias, device_recurrent_state,
        device_output, token_count, key_head_count, value_head_count, key_dimension,
        value_dimension, output_precision, channels, channels, channels, nullptr);
    if (status == cudaSuccess) status = cudaDeviceSynchronize();
    if (status == cudaSuccess) status = cudaMemcpy(host_conv_state, device_conv_state, conv_bytes, cudaMemcpyDeviceToHost);
    if (status == cudaSuccess) status = cudaMemcpy(host_recurrent_state, device_recurrent_state,
        recurrent_bytes, cudaMemcpyDeviceToHost);
    if (status == cudaSuccess && output_precision == 0)
        status = cudaMemcpy(host_output, device_output,
            static_cast<size_t>(expected_output_values) * sizeof(float), cudaMemcpyDeviceToHost);
    uint16_t* encoded = nullptr;
    if (status == cudaSuccess && output_precision == 1)
    {
        encoded = new (std::nothrow) uint16_t[expected_output_values];
        if (!encoded)
            status = cudaErrorMemoryAllocation;
        else
            status = cudaMemcpy(encoded, device_output,
                static_cast<size_t>(expected_output_values) * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    }
    if (status == cudaSuccess && output_precision == 1)
    {
        for (int index = 0; index < expected_output_values; ++index)
        {
            const uint32_t bits32 = static_cast<uint32_t>(encoded[index]) << 16;
            memcpy(&host_output[index], &bits32, sizeof(float));
        }
    }
    delete[] encoded;
    if (device_output) cudaFree(device_output);
    if (device_recurrent_state) cudaFree(device_recurrent_state);
    if (device_dt_bias) cudaFree(device_dt_bias);
    if (device_a_log) cudaFree(device_a_log);
    if (device_b) cudaFree(device_b);
    if (device_a) cudaFree(device_a);
    if (device_conv_output) cudaFree(device_conv_output);
    if (device_conv_state) cudaFree(device_conv_state);
    if (device_conv_weight) cudaFree(device_conv_weight);
    if (device_mixed_qkv) cudaFree(device_mixed_qkv);
    return static_cast<int>(status);
}

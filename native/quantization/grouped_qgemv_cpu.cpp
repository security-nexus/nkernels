#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#if defined(_WIN32)
#define GLYPHSHELL_EXPORT extern "C" __declspec(dllexport)
#else
#define GLYPHSHELL_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace
{
float half_to_float(std::uint16_t value)
{
    const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000u) << 16;
    std::uint32_t exponent = (value >> 10) & 0x1fu;
    std::uint32_t mantissa = value & 0x03ffu;
    std::uint32_t bits;
    if (exponent == 0)
    {
        if (mantissa == 0) bits = sign;
        else
        {
            exponent = 127u - 15u + 1u;
            while ((mantissa & 0x0400u) == 0)
            {
                mantissa <<= 1;
                --exponent;
            }
            mantissa &= 0x03ffu;
            bits = sign | (exponent << 23) | (mantissa << 13);
        }
    }
    else if (exponent == 31)
        bits = sign | 0x7f800000u | (mantissa << 13);
    else
        bits = sign | ((exponent + (127u - 15u)) << 23) | (mantissa << 13);
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

int read_code(const std::uint8_t* packed, int index, int bits)
{
    const int bit_offset = index * bits;
    const int byte_offset = bit_offset >> 3;
    const int shift = bit_offset & 7;
    int value = static_cast<int>(packed[byte_offset]) >> shift;
    if (shift + bits > 8)
        value |= static_cast<int>(packed[byte_offset + 1]) << (8 - shift);
    return value & ((1 << bits) - 1);
}

std::size_t row_bytes(int columns, int bits, int group_size)
{
    const int groups = (columns + group_size - 1) / group_size;
    const std::size_t full_group_bytes = 2u +
        (static_cast<std::size_t>(group_size) * static_cast<std::size_t>(bits) + 7u) / 8u;
    const int last_values = columns - (groups - 1) * group_size;
    const std::size_t last_group_bytes = 2u +
        (static_cast<std::size_t>(last_values) * static_cast<std::size_t>(bits) + 7u) / 8u;
    return static_cast<std::size_t>(groups - 1) * full_group_bytes + last_group_bytes;
}

float horizontal_sum(__m256 value)
{
    const __m128 low = _mm256_castps256_ps128(value);
    const __m128 high = _mm256_extractf128_ps(value, 1);
    __m128 sum = _mm_add_ps(low, high);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

float multiply_row(
    const std::uint8_t* row,
    const std::uint16_t* input,
    int columns,
    int bits,
    int group_size)
{
    const int quantization_maximum = (1 << (bits - 1)) - 1;
    const int groups = (columns + group_size - 1) / group_size;
    const std::size_t full_group_bytes = 2u +
        (static_cast<std::size_t>(group_size) * static_cast<std::size_t>(bits) + 7u) / 8u;
    __m256 total = _mm256_setzero_ps();
    float tail = 0.0f;
    for (int group = 0; group < groups; ++group)
    {
        const int group_start = group * group_size;
        const int count = std::min(group_size, columns - group_start);
        const std::uint8_t* encoded = row + static_cast<std::size_t>(group) * full_group_bytes;
        const std::uint16_t scale_bits = static_cast<std::uint16_t>(encoded[0]) |
            static_cast<std::uint16_t>(static_cast<std::uint16_t>(encoded[1]) << 8);
        const __m256 scale = _mm256_set1_ps(half_to_float(scale_bits));
        const __m256 maximum = _mm256_set1_ps(static_cast<float>(quantization_maximum));
        const std::uint8_t* packed = encoded + 2;
        int index = 0;
        alignas(32) int codes[8];
        for (; index + 8 <= count; index += 8)
        {
            for (int lane = 0; lane < 8; ++lane)
                codes[lane] = read_code(packed, index + lane, bits);
            const __m256 weights = _mm256_mul_ps(
                _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_load_si256(
                    reinterpret_cast<const __m256i*>(codes))), maximum), scale);
            const __m128i encoded_input = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(input + group_start + index));
            const __m256 activations = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(encoded_input), 16));
            total = _mm256_fmadd_ps(weights, activations, total);
        }
        for (; index < count; ++index)
        {
            const float weight = static_cast<float>(read_code(packed, index, bits) - quantization_maximum) *
                half_to_float(scale_bits);
            std::uint32_t activation_bits = static_cast<std::uint32_t>(input[group_start + index]) << 16;
            float activation;
            std::memcpy(&activation, &activation_bits, sizeof(activation));
            tail = std::fma(weight, activation, tail);
        }
    }
    return horizontal_sum(total) + tail;
}
}

GLYPHSHELL_EXPORT int glyphshell_grouped_qgemv_cpu(
    const std::uint8_t* weights,
    std::size_t weight_bytes,
    const std::uint16_t* input,
    int input_length,
    float* output,
    int output_length,
    int rows,
    int columns,
    int bits,
    int group_size,
    int first_row,
    int row_count,
    int worker_count)
{
    if (!weights || !input || !output || rows <= 0 || columns <= 0 || input_length != columns ||
        bits < 2 || bits > 5 || group_size <= 0 || first_row < 0 || row_count <= 0 ||
        first_row + row_count > rows || output_length < row_count || worker_count <= 0)
        return 1;
    const std::size_t stride = row_bytes(columns, bits, group_size);
    if (weight_bytes < static_cast<std::size_t>(rows) * stride) return 1;

#if defined(_OPENMP)
#pragma omp parallel for schedule(static) num_threads(worker_count)
#endif
    for (int local_row = 0; local_row < row_count; ++local_row)
    {
        const int row = first_row + local_row;
        output[local_row] = multiply_row(
            weights + static_cast<std::size_t>(row) * stride,
            input,
            columns,
            bits,
            group_size);
    }
    return 0;
}

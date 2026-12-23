// Exact-layer recipe v1. This is an opt-in numerical variant, not a
// transcription of CUDA rsqrtf/powf/sincosf. Table bytes belong to the recipe.
#ifndef GLYPHSHELL_EXACT_LAYER_MATH_H
#define GLYPHSHELL_EXACT_LAYER_MATH_H
#include <stdint.h>
#include <stddef.h>
#include <cmath>
#include <cstring>
#if defined(__CUDACC__)
#define GS_LAYER_FN static __host__ __device__ __forceinline__
#else
#define GS_LAYER_FN static inline
#endif

GS_LAYER_FN uint32_t gs_layer_bits(float value)
{
#if defined(__CUDA_ARCH__)
    return __float_as_uint(value);
#else
    uint32_t bits; std::memcpy(&bits, &value, sizeof(bits)); return bits;
#endif
}
GS_LAYER_FN float gs_layer_float(uint32_t bits)
{
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float value; std::memcpy(&value, &bits, sizeof(value)); return value;
#endif
}
// Explicit PTX rounding excludes contraction and .ftz on the device. Host
// callers must establish RN with FTZ/DAZ disabled (the CPU stream contract).
GS_LAYER_FN float gs_layer_mul(float a, float b)
{
#if defined(__CUDA_ARCH__)
    float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
#else
    return a * b;
#endif
}
GS_LAYER_FN float gs_layer_add(float a, float b)
{
#if defined(__CUDA_ARCH__)
    float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
#else
    return a + b;
#endif
}
GS_LAYER_FN float gs_layer_div(float a, float b)
{
#if defined(__CUDA_ARCH__)
    float r; asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r;
#else
    return a / b;
#endif
}
GS_LAYER_FN float gs_layer_fma(float a, float b, float c)
{
#if defined(__CUDA_ARCH__)
    float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r;
#else
    return std::fmaf(a, b, c);
#endif
}
GS_LAYER_FN float gs_layer_bf16(uint16_t value) { return gs_layer_float(static_cast<uint32_t>(value) << 16); }
GS_LAYER_FN uint16_t gs_layer_write(float value)
{
    uint32_t bits = gs_layer_bits(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fffu;
    if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

// 512 immutable FP32 seeds: exponent parity * 256 + top eight mantissa
// bits. m is in [1,4); y is refined exactly three times, then scaled by
// 2^-k for x=m*2^(2k). This promises deterministic recipe arithmetic, not
// a correctly rounded inverse or parity with the ordinary GPU variant.
GS_LAYER_FN float gs_layer_rsqrt(float x, const float* seeds)
{
    uint32_t bits = gs_layer_bits(x);
    const uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u || (bits >> 31 && magnitude != 0)) return gs_layer_float(0x7fc00000u);
    if (magnitude == 0) return gs_layer_float((bits & 0x80000000u) | 0x7f800000u);
    if (magnitude == 0x7f800000u) return 0.0f;
    int exponent = static_cast<int>((bits >> 23) & 255u) - 127;
    uint32_t mantissa = bits & 0x7fffffu;
    if ((bits & 0x7f800000u) == 0)
    {
        exponent = -126;
        while ((mantissa & 0x800000u) == 0) { mantissa <<= 1; --exponent; }
        mantissa &= 0x7fffffu;
    }
    const int parity = exponent & 1;
    const int k = (exponent - parity) / 2;
    const float m = gs_layer_float((static_cast<uint32_t>(127 + parity) << 23) | mantissa);
    float y = seeds[parity * 256 + (mantissa >> 15)];
    const float half_m = gs_layer_mul(0.5f, m);
    for (int iteration = 0; iteration < 3; ++iteration)
    {
        const float yy = gs_layer_mul(y, y);
        const float correction = gs_layer_fma(-half_m, yy, 1.5f);
        y = gs_layer_mul(y, correction);
    }
    return gs_layer_mul(y, gs_layer_float(static_cast<uint32_t>(127 - k) << 23));
}
GS_LAYER_FN float gs_layer_inverse(float squared_sum, int width, float epsilon, const float* seeds)
{
    return gs_layer_rsqrt(gs_layer_add(gs_layer_div(squared_sum, static_cast<float>(width)), epsilon), seeds);
}
GS_LAYER_FN float gs_layer_scaled(uint16_t input, uint16_t weight, float inverse)
{
    return gs_layer_mul(gs_layer_mul(gs_layer_bf16(input), inverse), gs_layer_add(1.0f, gs_layer_bf16(weight)));
}
GS_LAYER_FN float gs_layer_rotary_left(float left, float right, float sine, float cosine)
{
    return gs_layer_add(gs_layer_mul(left, cosine), -gs_layer_mul(right, sine));
}
GS_LAYER_FN float gs_layer_rotary_right(float left, float right, float sine, float cosine)
{
    return gs_layer_add(gs_layer_mul(right, cosine), gs_layer_mul(left, sine));
}

#if !defined(__CUDA_ARCH__)
// CPU transcription, no allocation. Export wrappers validate complete spans,
// aliasing, table identity and FP environment before entering these leaves.
static inline float gs_layer_cpu_sum(const uint16_t* input, int width)
{
    float lanes[256] = {};
    for (int lane = 0; lane < 256; ++lane)
        for (int column = lane; column < width; column += 256)
        {
            const float value = gs_layer_bf16(input[column]);
            lanes[lane] = gs_layer_fma(value, value, lanes[lane]);
        }
    for (int stride = 128; stride; stride >>= 1)
        for (int lane = 0; lane < stride; ++lane) lanes[lane] = gs_layer_add(lanes[lane], lanes[lane + stride]);
    return lanes[0];
}
static inline void gs_layer_cpu_rms_norm(const uint16_t* input, const uint16_t* weight, uint16_t* output,
    int vectors, int width, float epsilon, const float* seeds)
{
    for (int vector = 0; vector < vectors; ++vector)
    {
        const size_t offset = static_cast<size_t>(vector) * width;
        const float inverse = gs_layer_inverse(gs_layer_cpu_sum(input + offset, width), width, epsilon, seeds);
        for (int column = 0; column < width; ++column)
            output[offset + column] = gs_layer_write(gs_layer_scaled(input[offset + column], weight[column], inverse));
    }
}
static inline void gs_layer_cpu_rope(const uint16_t* input, const uint16_t* weight, uint16_t* output,
    int heads, int width, int rotary, int input_stride, int position, float epsilon,
    const float* seeds, const float* rope)
{
    for (int head = 0; head < heads; ++head)
    {
        const uint16_t* source = input + static_cast<size_t>(head) * input_stride;
        uint16_t* destination = output + static_cast<size_t>(head) * width;
        const float inverse = gs_layer_inverse(gs_layer_cpu_sum(source, width), width, epsilon, seeds);
        for (int pair = 0; pair < rotary / 2; ++pair)
        {
            const float left = gs_layer_scaled(source[pair], weight[pair], inverse);
            const float right = gs_layer_scaled(source[pair + rotary / 2], weight[pair + rotary / 2], inverse);
            const size_t at = static_cast<size_t>(position) * rotary + pair * 2;
            destination[pair] = gs_layer_write(gs_layer_rotary_left(left, right, rope[at], rope[at + 1]));
            destination[pair + rotary / 2] = gs_layer_write(gs_layer_rotary_right(left, right, rope[at], rope[at + 1]));
        }
        for (int column = rotary; column < width; ++column)
            destination[column] = gs_layer_write(gs_layer_scaled(source[column], weight[column], inverse));
    }
}
#endif
#undef GS_LAYER_FN
#endif

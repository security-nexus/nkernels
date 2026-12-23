/*
 * glyphshell_attention_exact_exp.h: the one exponent of the bit-exact
 * attention policy, shared by the original CPU and GPU implementations.
 *
 * gs_attention_exact_exp(d) computes e^d for d = (value - running max) <= 0
 * as a fixed sequence of IEEE binary32 operations, each rounded to nearest
 * even, with explicit fused multiply-adds and nothing else: no contraction,
 * no approximate instructions, subnormals kept (CUDA: -ftz=false; host: FTZ
 * and DAZ off). Any IEEE-conforming device therefore produces the same bits.
 *
 *   NaN in             -> the same NaN out
 *   d < -104           -> +0 (below half the smallest subnormal)
 *   t   = d * log2(e)
 *   n_f = (t + 1.5*2^23) - 1.5*2^23           round to nearest even, |t| < 2^22
 *   r   = fma(n_f, -C1, d), r = fma(n_f, -C2, r)   Cody-Waite, Cephes split:
 *         C1 = 0.693359375 (exact, 9 bits), C2 = -2.12194440e-4
 *   p   = Cephes degree-5 minimax polynomial in r (Horner, fma)
 *   y   = fma(p, r*r, r) + 1
 *   n   = (int)n_f in [-150, 0]
 *   n >= -126: y * 2^n;  otherwise (y * 2^(n+64)) * 2^-64
 *   (the first product is exact, so a subnormal result is rounded once)
 *
 * Measured accuracy (CpuStream self-test, every float in [-104, 0] against
 * double exp, in ulps of the correctly rounded binary32 result): recorded in
 * glyphshell_cpu_stream.h next to gcs_attention_exact_submit.
 *
 * Host builds: plain * and + (MSVC /fp:precise without /fp:contract does not
 * contract them) and std::fmaf (correctly rounded). nvcc builds (__NVCC__,
 * the production toolchain): __fmul_rn / __fadd_rn / __fmaf_rn / __fdiv_rn,
 * which are never contracted or approximated (subnormals follow -ftz, which
 * must be false). clang CUDA builds (__clang__ with __CUDA__, the alternate
 * branch of inference_kernels.cu, which includes no CUDA headers): the same
 * operations as inline PTX mul.rn / add.rn / fma.rn / div.rn.f32 (an explicit
 * rounding modifier excludes contraction; no .ftz). GS_EXACT_FDIV is provided
 * for the callers' finalize and is not used by the exponent. A translation
 * unit may predefine GS_ATTENTION_EXACT_FN to supply its own qualifiers.
 */
#ifndef GLYPHSHELL_ATTENTION_EXACT_EXP_H
#define GLYPHSHELL_ATTENTION_EXACT_EXP_H

#if defined(__NVCC__)
#ifndef GS_ATTENTION_EXACT_FN
#define GS_ATTENTION_EXACT_FN static __device__ __forceinline__
#endif
#define GS_EXACT_FMUL(a, b) __fmul_rn((a), (b))
#define GS_EXACT_FADD(a, b) __fadd_rn((a), (b))
#define GS_EXACT_FMA(a, b, c) __fmaf_rn((a), (b), (c))
#define GS_EXACT_FDIV(a, b) __fdiv_rn((a), (b))
GS_ATTENTION_EXACT_FN float gs_attention_exact_bits_to_float(unsigned int bits)
{
    return __int_as_float((int)bits);
}
#elif defined(__clang__) && defined(__CUDA__)
#ifndef GS_ATTENTION_EXACT_FN
#define GS_ATTENTION_EXACT_FN static __attribute__((device)) __attribute__((always_inline)) inline
#endif
GS_ATTENTION_EXACT_FN float gs_attention_exact_fmul(float a, float b)
{
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
GS_ATTENTION_EXACT_FN float gs_attention_exact_fadd(float a, float b)
{
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
GS_ATTENTION_EXACT_FN float gs_attention_exact_fma(float a, float b, float c)
{
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}
GS_ATTENTION_EXACT_FN float gs_attention_exact_fdiv(float a, float b)
{
    float r;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
#define GS_EXACT_FMUL(a, b) gs_attention_exact_fmul((a), (b))
#define GS_EXACT_FADD(a, b) gs_attention_exact_fadd((a), (b))
#define GS_EXACT_FMA(a, b, c) gs_attention_exact_fma((a), (b), (c))
#define GS_EXACT_FDIV(a, b) gs_attention_exact_fdiv((a), (b))
GS_ATTENTION_EXACT_FN float gs_attention_exact_bits_to_float(unsigned int bits)
{
    float value;
    asm("mov.b32 %0, %1;" : "=f"(value) : "r"(bits));
    return value;
}
#else
#include <cmath>
#include <cstdint>
#include <cstring>
#ifndef GS_ATTENTION_EXACT_FN
#define GS_ATTENTION_EXACT_FN inline
#endif
#define GS_EXACT_FMUL(a, b) ((a) * (b))
#define GS_EXACT_FADD(a, b) ((a) + (b))
#define GS_EXACT_FMA(a, b, c) std::fmaf((a), (b), (c))
#define GS_EXACT_FDIV(a, b) ((a) / (b))
GS_ATTENTION_EXACT_FN float gs_attention_exact_bits_to_float(unsigned int bits)
{
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
#endif

GS_ATTENTION_EXACT_FN float gs_attention_exact_exp(float d)
{
    if (d != d) return d;                                    // NaN propagates
    if (d < -104.0f) return 0.0f;                            // below the smallest subnormal
    const float t = GS_EXACT_FMUL(d, 1.44269504088896341f);  // log2(e) as float
    const float n_f = GS_EXACT_FADD(GS_EXACT_FADD(t, 12582912.0f), -12582912.0f);
    float r = GS_EXACT_FMA(n_f, -0.693359375f, d);           // Cephes ln2 high part
    r = GS_EXACT_FMA(n_f, 2.12194440e-4f, r);                // minus the ln2 low part (C2 = -2.12194440e-4)
    float p = 1.9875691500e-4f;
    p = GS_EXACT_FMA(p, r, 1.3981999507e-3f);
    p = GS_EXACT_FMA(p, r, 8.3334519073e-3f);
    p = GS_EXACT_FMA(p, r, 4.1665795894e-2f);
    p = GS_EXACT_FMA(p, r, 1.6666665459e-1f);
    p = GS_EXACT_FMA(p, r, 5.0000001201e-1f);
    const float rr = GS_EXACT_FMUL(r, r);
    float y = GS_EXACT_FMA(p, rr, r);
    y = GS_EXACT_FADD(y, 1.0f);
    const int n = (int)n_f;                                  // in [-150, 0]
    if (n >= -126) return GS_EXACT_FMUL(y, gs_attention_exact_bits_to_float((unsigned int)(n + 127) << 23));
    return GS_EXACT_FMUL(GS_EXACT_FMUL(y, gs_attention_exact_bits_to_float((unsigned int)(n + 64 + 127) << 23)),
        gs_attention_exact_bits_to_float((unsigned int)(127 - 64) << 23));
}

#endif

// Page-mapped attention with explicit FP32 operation order. This kernel
// processes history and an optional direct token, and can continue from an
// existing attention state. It uses the shared exact exponent routine in
// native/common/glyphshell_attention_exact_exp.h.
//
// Per query head, per token in order (block = next_pow2(head_width) lanes):
//   e[lane] = fmul(q[lane], k[lane])           lanes >= head_width: 0
//   e[lane] = fadd(e[lane], e[lane + w])       w = blockDim/2 .. 1
//   score   = fmul(e[0], scale)
//   next    = score > m ? score : m
//   pw      = l == 0 ? 0 : exp(fadd(m, -next)),  tw = exp(fadd(score, -next))
//   m = next, l = fma(pw, l, tw), acc = fma(acc, pw, fmul(v, tw))
// then optionally the running state is stored (unnormalized), and the output
// is finalized as the original: l > 0 ? fdiv(acc, l) : 0, BF16 written with
// gs_attention_write semantics (software RNE, Inf/NaN truncated).
//
// This translation unit is compiled with -fmad=false -ftz=false
// -prec-div=true -prec-sqrt=true (CMakeLists): the explicit operations above
// already exclude contraction; the flags make the numerics explicit.
typedef unsigned short uint16_t;
typedef signed int int32_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

#if defined(__clang__)
#define GX_DEVICE __attribute__((device))
#define GX_GLOBAL __attribute__((global))
#define GX_SHARED __attribute__((shared))
#define GX_FORCEINLINE __attribute__((always_inline)) inline
#include <__clang_cuda_builtin_vars.h>
extern "C" GX_DEVICE void __syncthreads(void);
#else
#define GX_DEVICE __device__
#define GX_GLOBAL __global__
#define GX_SHARED __shared__
#define GX_FORCEINLINE __forceinline__
#endif

#define GS_ATTENTION_EXACT_FN static GX_DEVICE GX_FORCEINLINE
#include "glyphshell_attention_exact_exp.h"

static GX_DEVICE GX_FORCEINLINE float gx_read_bf16(const uint16_t* source, uint64_t index)
{
    return gs_attention_exact_bits_to_float((uint32_t)source[index] << 16u);
}

// gs_attention_write (uint16_t overload), transcribed.
static GX_DEVICE GX_FORCEINLINE void gx_write_bf16(uint16_t* destination, uint64_t index, float value)
{
    union {
        float value;
        uint32_t bits;
    } projection;
    projection.value = value;
    const uint32_t exponent = projection.bits & 0x7f800000u;
    if (exponent != 0x7f800000u)
        projection.bits += 0x7fffu + ((projection.bits >> 16u) & 1u);
    destination[index] = (uint16_t)(projection.bits >> 16u);
}

// NaN canonicalization at the stores, exactly as the CPU kernel does
// (exact_canonical in CpuStream): a NaN that only passed through (an input
// state with a payload and an empty range) must leave as 0x7fffffff too.
static GX_DEVICE GX_FORCEINLINE float gx_canonical(float value)
{
    return value != value ? gs_attention_exact_bits_to_float(0x7fffffffu) : value;
}

// Lane 0's per-token update; exchange[256..259] = m, l, prior weight, token weight.
static GX_DEVICE GX_FORCEINLINE void gx_exact_step(float* exchange, float scale)
{
    const float score = GS_EXACT_FMUL(exchange[0], scale);
    const float prior_maximum = exchange[256];
    const float next_maximum = score > prior_maximum ? score : prior_maximum;
    const float prior_weight = exchange[257] == 0.0f
        ? 0.0f
        : gs_attention_exact_exp(GS_EXACT_FADD(prior_maximum, -next_maximum));
    const float token_weight = gs_attention_exact_exp(GS_EXACT_FADD(score, -next_maximum));
    exchange[256] = next_maximum;
    exchange[257] = GS_EXACT_FMA(prior_weight, exchange[257], token_weight);
    exchange[258] = prior_weight;
    exchange[259] = token_weight;
}

static GX_DEVICE GX_FORCEINLINE float gx_log(float value)
{
    float result;
    asm("lg2.approx.f32 %0, %1;" : "=f"(result) : "f"(value));
    return GS_EXACT_FMUL(result, 0.6931471805599453f);
}

// Status per (row, head): 0 ok, 1 request out of range, 2 a history page was
// invalid (that token is skipped, as in the original), 3 history start past
// the history length (nothing is written but the status).
extern "C" GX_GLOBAL void glyphshell_page_mapped_attention_exact_bfloat16(
    const uint16_t* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    const uint16_t* direct_key,
    const uint16_t* direct_value,
    const int32_t* page_table,
    const uint32_t* row_requests,
    const uint32_t* history_lengths,
    const uint32_t* history_starts,
    const float* in_max,
    const float* in_sum,
    const float* in_acc,
    float* out_max,
    float* out_sum,
    float* out_acc,
    uint16_t* output,
    float* log_sum_exp,
    uint32_t* status,
    uint32_t request_count,
    uint32_t query_rows,
    uint32_t query_heads,
    uint32_t cache_heads,
    uint32_t head_width,
    uint32_t page_tokens,
    uint32_t logical_page_stride,
    uint32_t physical_page_count,
    float scale)
{
    GX_SHARED float exchange[260];
    const uint32_t row = blockIdx.x;
    const uint32_t query_head = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (row >= query_rows || query_head >= query_heads || head_width > 256u)
        return;

    const uint32_t state_index = row * query_heads + query_head;
    const uint32_t request = row_requests[row];
    if (request >= request_count) {
        if (lane == 0u)
            status[state_index] = 1u;
        return;
    }
    const uint32_t history = history_lengths[request];
    const uint32_t start = history_starts != 0 ? history_starts[request] : 0u;
    if (start > history) {
        if (lane == 0u)
            status[state_index] = 3u;
        return;
    }
    const uint32_t cache_head = query_head / (query_heads / cache_heads);
    const uint64_t query_base = ((uint64_t)row * query_heads + query_head) * head_width;
    const uint64_t state_base = (uint64_t)state_index * head_width;
    float accumulator = in_acc != 0 && lane < head_width ? in_acc[state_base + lane] : 0.0f;

    if (lane == 0u) {
        exchange[256] = in_max != 0 ? in_max[state_index] : -3.402823466e+38f;
        exchange[257] = in_sum != 0 ? in_sum[state_index] : 0.0f;
        exchange[259] = 0.0f;
        status[state_index] = 0u;
    }
    __syncthreads();

    for (uint32_t token = start; token < history; ++token) {
        const uint32_t logical_page = token / page_tokens;
        const uint32_t page_offset = token - logical_page * page_tokens;
        const int32_t physical_page = logical_page < logical_page_stride
            ? page_table[(uint64_t)request * logical_page_stride + logical_page]
            : -1;
        const bool page_valid = physical_page >= 0 && (uint32_t)physical_page < physical_page_count;
        const uint64_t cache_base = page_valid
            ? (((uint64_t)(uint32_t)physical_page * page_tokens + page_offset) * cache_heads + cache_head) * head_width
            : 0u;

        exchange[lane] = lane < head_width && page_valid
            ? GS_EXACT_FMUL(gx_read_bf16(query, query_base + lane), gx_read_bf16(key_cache, cache_base + lane))
            : 0.0f;
        __syncthreads();
        for (uint32_t width = blockDim.x >> 1; width > 0; width >>= 1) {
            if (lane < width)
                exchange[lane] = GS_EXACT_FADD(exchange[lane], exchange[lane + width]);
            __syncthreads();
        }

        if (lane == 0u) {
            if (!page_valid) {
                status[state_index] = 2u;
                exchange[258] = 1.0f;
                exchange[259] = 0.0f;
            } else {
                gx_exact_step(exchange, scale);
            }
        }
        __syncthreads();
        if (lane < head_width && page_valid)
            accumulator = GS_EXACT_FMA(accumulator, exchange[258],
                GS_EXACT_FMUL(gx_read_bf16(value_cache, cache_base + lane), exchange[259]));
        __syncthreads();
    }

    if (direct_key != 0 && direct_value != 0) {
        const uint64_t direct_base = ((uint64_t)row * cache_heads + cache_head) * head_width;
        exchange[lane] = lane < head_width
            ? GS_EXACT_FMUL(gx_read_bf16(query, query_base + lane), gx_read_bf16(direct_key, direct_base + lane))
            : 0.0f;
        __syncthreads();
        for (uint32_t width = blockDim.x >> 1; width > 0; width >>= 1) {
            if (lane < width)
                exchange[lane] = GS_EXACT_FADD(exchange[lane], exchange[lane + width]);
            __syncthreads();
        }
        if (lane == 0u)
            gx_exact_step(exchange, scale);
        __syncthreads();
        if (lane < head_width)
            accumulator = GS_EXACT_FMA(accumulator, exchange[258],
                GS_EXACT_FMUL(gx_read_bf16(direct_value, direct_base + lane), exchange[259]));
        __syncthreads();
    }

    // The exact running state (before finalize), for a later continuation or
    // a bit-for-bit comparison with the CPU kernel. NaNs in the sum and the
    // accumulator are stored canonical; the maximum is stored as selected.
    if (out_acc != 0 && lane < head_width)
        out_acc[state_base + lane] = gx_canonical(accumulator);
    if (lane == 0u && out_max != 0) {
        out_max[state_index] = exchange[256];
        out_sum[state_index] = gx_canonical(exchange[257]);
    }
    if (output != 0 && lane < head_width) {
        const float normalized = exchange[257] > 0.0f ? GS_EXACT_FDIV(accumulator, exchange[257]) : 0.0f;
        gx_write_bf16(output, query_base + lane, gx_canonical(normalized));
    }
    // Not part of the exact contract (approximate log, as in the original).
    if (lane == 0u && log_sum_exp != 0)
        log_sum_exp[state_index] = exchange[257] > 0.0f
            ? GS_EXACT_FADD(exchange[256], gx_log(exchange[257]))
            : -3.402823466e+38f;
}

// Operation 0x104: one warp owns one (row, query head). Lane L owns dimensions
// L + 32*j. The first three levels of the legacy 256-element tree are explicit
// register folds (d with d+128, then +64, then +32); widths 16..1 use shuffles
// with the same lower-index/upper-index pairing. Query and accumulator lanes
// remain resident, and the next token's K/V rows are register-prefetched while
// the current value row remains in a second register bank.
extern "C" GX_GLOBAL void glyphshell_page_mapped_attention_exact_fast_bfloat16(
    const uint16_t* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    const uint16_t* direct_key,
    const uint16_t* direct_value,
    const int32_t* page_table,
    const uint32_t* row_requests,
    const uint32_t* history_lengths,
    const uint32_t* history_starts,
    const float* in_max,
    const float* in_sum,
    const float* in_acc,
    float* out_max,
    float* out_sum,
    float* out_acc,
    uint16_t* output,
    float* log_sum_exp,
    uint32_t* status,
    uint32_t request_count,
    uint32_t query_rows,
    uint32_t query_heads,
    uint32_t cache_heads,
    uint32_t head_width,
    uint32_t page_tokens,
    uint32_t logical_page_stride,
    uint32_t physical_page_count,
    float scale)
{
    const uint32_t row = blockIdx.x;
    const uint32_t query_head = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (row >= query_rows || query_head >= query_heads || head_width > 256u)
        return;

    const uint32_t state_index = row * query_heads + query_head;
    const uint32_t request = row_requests[row];
    if (request >= request_count) {
        if (lane == 0u)
            status[state_index] = 1u;
        return;
    }
    const uint32_t history = history_lengths[request];
    const uint32_t start = history_starts != 0 ? history_starts[request] : 0u;
    if (start > history) {
        if (lane == 0u)
            status[state_index] = 3u;
        return;
    }

    const uint32_t cache_head = query_head / (query_heads / cache_heads);
    const uint64_t query_base = ((uint64_t)row * query_heads + query_head) * head_width;
    const uint64_t state_base = (uint64_t)state_index * head_width;
    float query_values[8];
    float accumulator[8];
    float key_values[8];
    float value_values[8];
    float next_values[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t dimension = lane + 32u * j;
        query_values[j] = dimension < head_width ? gx_read_bf16(query, query_base + dimension) : 0.0f;
        accumulator[j] = in_acc != 0 && dimension < head_width ? in_acc[state_base + dimension] : 0.0f;
        key_values[j] = 0.0f;
        value_values[j] = 0.0f;
        next_values[j] = 0.0f;
    }

    float maximum = in_max != 0 ? in_max[state_index] : -3.402823466e+38f;
    float sum = in_sum != 0 ? in_sum[state_index] : 0.0f;
    uint32_t reduction_width = 1u;
    while (reduction_width < head_width)
        reduction_width <<= 1u;
    if (lane == 0u)
        status[state_index] = 0u;

    uint32_t logical_page = start / page_tokens;
    uint32_t page_offset = start - logical_page * page_tokens;
    int32_t physical_page = logical_page < logical_page_stride
        ? page_table[(uint64_t)request * logical_page_stride + logical_page]
        : -1;
    bool page_valid = physical_page >= 0 && (uint32_t)physical_page < physical_page_count;
    uint64_t cache_base = page_valid
        ? (((uint64_t)(uint32_t)physical_page * page_tokens + page_offset) * cache_heads + cache_head) * head_width
        : 0u;
    if (start < history) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t dimension = lane + 32u * j;
            if (dimension < head_width && page_valid) {
                key_values[j] = gx_read_bf16(key_cache, cache_base + dimension);
                value_values[j] = gx_read_bf16(value_cache, cache_base + dimension);
            }
        }
    }

    for (uint32_t token = start; token < history; ++token) {
        float products[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j)
            products[j] = GS_EXACT_FMUL(query_values[j], key_values[j]);
        if (reduction_width >= 256u) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j)
                products[j] = GS_EXACT_FADD(products[j], products[j + 4u]);
        }
        if (reduction_width >= 128u) {
            products[0] = GS_EXACT_FADD(products[0], products[2]);
            products[1] = GS_EXACT_FADD(products[1], products[3]);
        }
        float reduced = reduction_width >= 64u
            ? GS_EXACT_FADD(products[0], products[1])
            : products[0];
        for (uint32_t width = reduction_width >= 32u ? 16u : reduction_width >> 1u;
             width > 0u; width >>= 1u) {
            const float partner = __shfl_down_sync(0xffffffffu, reduced, width);
            if (lane < width)
                reduced = GS_EXACT_FADD(reduced, partner);
        }
        const float score = GS_EXACT_FMUL(__shfl_sync(0xffffffffu, reduced, 0), scale);

        // Advance the logical row counters and prefetch token+1. The physical
        // page table is consulted only when the next token crosses a page.
        uint32_t next_logical_page = logical_page;
        uint32_t next_page_offset = page_offset + 1u;
        int32_t next_physical_page = physical_page;
        if (next_page_offset == page_tokens) {
            next_page_offset = 0u;
            ++next_logical_page;
            next_physical_page = next_logical_page < logical_page_stride
                ? page_table[(uint64_t)request * logical_page_stride + next_logical_page]
                : -1;
        }
        const bool next_page_valid = next_physical_page >= 0 && (uint32_t)next_physical_page < physical_page_count;
        const uint64_t next_cache_base = next_page_valid
            ? (((uint64_t)(uint32_t)next_physical_page * page_tokens + next_page_offset) * cache_heads + cache_head) * head_width
            : 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t dimension = lane + 32u * j;
            if (token + 1u < history && dimension < head_width && next_page_valid) {
                key_values[j] = gx_read_bf16(key_cache, next_cache_base + dimension);
                next_values[j] = gx_read_bf16(value_cache, next_cache_base + dimension);
            } else {
                key_values[j] = 0.0f;
                next_values[j] = 0.0f;
            }
        }

        float prior_weight;
        float token_weight;
        if (page_valid) {
            const float next_maximum = score > maximum ? score : maximum;
            const float prior_argument = GS_EXACT_FADD(maximum, -next_maximum);
            const float token_argument = GS_EXACT_FADD(score, -next_maximum);
            // Half of the warp evaluates each independent exponent. The two
            // selected values are then broadcast; every lane updates identical
            // m/l state without shared memory.
            const float exponent = gs_attention_exact_exp(lane < 16u ? prior_argument : token_argument);
            prior_weight = sum == 0.0f ? 0.0f : __shfl_sync(0xffffffffu, exponent, 0);
            token_weight = __shfl_sync(0xffffffffu, exponent, 16);
            maximum = next_maximum;
            sum = GS_EXACT_FMA(prior_weight, sum, token_weight);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j)
                accumulator[j] = GS_EXACT_FMA(accumulator[j], prior_weight,
                    GS_EXACT_FMUL(value_values[j], token_weight));
        } else if (lane == 0u) {
            status[state_index] = 2u;
        }

#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j)
            value_values[j] = next_values[j];
        logical_page = next_logical_page;
        page_offset = next_page_offset;
        physical_page = next_physical_page;
        page_valid = next_page_valid;
    }

    if (direct_key != 0 && direct_value != 0) {
        const uint64_t direct_base = ((uint64_t)row * cache_heads + cache_head) * head_width;
        float products[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t dimension = lane + 32u * j;
            const float key = dimension < head_width ? gx_read_bf16(direct_key, direct_base + dimension) : 0.0f;
            products[j] = GS_EXACT_FMUL(query_values[j], key);
        }
        if (reduction_width >= 256u) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j)
                products[j] = GS_EXACT_FADD(products[j], products[j + 4u]);
        }
        if (reduction_width >= 128u) {
            products[0] = GS_EXACT_FADD(products[0], products[2]);
            products[1] = GS_EXACT_FADD(products[1], products[3]);
        }
        float reduced = reduction_width >= 64u
            ? GS_EXACT_FADD(products[0], products[1])
            : products[0];
        for (uint32_t width = reduction_width >= 32u ? 16u : reduction_width >> 1u;
             width > 0u; width >>= 1u) {
            const float partner = __shfl_down_sync(0xffffffffu, reduced, width);
            if (lane < width)
                reduced = GS_EXACT_FADD(reduced, partner);
        }
        const float score = GS_EXACT_FMUL(__shfl_sync(0xffffffffu, reduced, 0), scale);
        const float next_maximum = score > maximum ? score : maximum;
        const float prior_argument = GS_EXACT_FADD(maximum, -next_maximum);
        const float token_argument = GS_EXACT_FADD(score, -next_maximum);
        const float exponent = gs_attention_exact_exp(lane < 16u ? prior_argument : token_argument);
        const float prior_weight = sum == 0.0f ? 0.0f : __shfl_sync(0xffffffffu, exponent, 0);
        const float token_weight = __shfl_sync(0xffffffffu, exponent, 16);
        maximum = next_maximum;
        sum = GS_EXACT_FMA(prior_weight, sum, token_weight);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t dimension = lane + 32u * j;
            if (dimension < head_width)
                accumulator[j] = GS_EXACT_FMA(accumulator[j], prior_weight,
                    GS_EXACT_FMUL(gx_read_bf16(direct_value, direct_base + dimension), token_weight));
        }
    }

#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t dimension = lane + 32u * j;
        if (dimension >= head_width)
            continue;
        if (out_acc != 0)
            out_acc[state_base + dimension] = gx_canonical(accumulator[j]);
        if (output != 0) {
            const float normalized = sum > 0.0f ? GS_EXACT_FDIV(accumulator[j], sum) : 0.0f;
            gx_write_bf16(output, query_base + dimension, gx_canonical(normalized));
        }
    }
    if (lane == 0u) {
        if (out_max != 0) {
            out_max[state_index] = maximum;
            out_sum[state_index] = gx_canonical(sum);
        }
        if (log_sum_exp != 0)
            log_sum_exp[state_index] = sum > 0.0f
                ? GS_EXACT_FADD(maximum, gx_log(sum))
                : -3.402823466e+38f;
    }
}

// Operation 0x105: one block owns one query head and up to 32 consecutive
// queries. Warp q retains query q's independent (m, l, acc) state. For each
// token in the union of the causal ranges, the block reads that head's BF16 K/V
// row once into shared memory; eligible warps then perform precisely the 0x104
// dimension ownership, fold tree, exponent sequence and fused state updates.
// No partial softmax state is merged and every query visits its tokens in order.
extern "C" GX_GLOBAL __launch_bounds__(1024) void glyphshell_page_mapped_attention_exact_causal_tile_bfloat16(
    const uint16_t* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    const int32_t* page_table,
    const uint32_t* history_starts,
    const uint32_t* history_ends,
    const float* in_max,
    const float* in_sum,
    const float* in_acc,
    float* out_max,
    float* out_sum,
    float* out_acc,
    uint16_t* output,
    uint32_t* status,
    uint32_t query_count,
    uint32_t query_heads,
    uint32_t cache_heads,
    uint32_t head_width,
    uint32_t page_tokens,
    uint32_t logical_page_stride,
    uint32_t physical_page_count,
    float scale)
{
    // 1,024 bytes of BF16 K/V plus two 64-bit control words = 1,040 bytes.
    GX_SHARED uint64_t control[2];
    GX_SHARED uint16_t cache_rows[512];
    const uint32_t query_head = blockIdx.x;
    const uint32_t thread = threadIdx.x;
    const uint32_t warp = thread >> 5u;
    const uint32_t lane = thread & 31u;
    if (query_head >= query_heads || head_width > 256u)
        return;

    const bool live_query = warp < query_count;
    const uint32_t start = live_query ? history_starts[warp] : 0u;
    const uint32_t end = live_query ? history_ends[warp] : 0u;
    const bool valid_range = live_query && start <= end;
    if (thread == 0u) {
        uint32_t first = 0xffffffffu;
        uint32_t last = 0u;
        for (uint32_t q = 0u; q < query_count; ++q) {
            const uint32_t q_start = history_starts[q];
            const uint32_t q_end = history_ends[q];
            if (q_start <= q_end) {
                first = q_start < first ? q_start : first;
                last = q_end > last ? q_end : last;
            }
        }
        if (first == 0xffffffffu)
            first = last = 0u;
        control[0] = (uint64_t)first | ((uint64_t)last << 32u);
    }
    __syncthreads();
    const uint32_t first_token = (uint32_t)control[0];
    const uint32_t last_token = (uint32_t)(control[0] >> 32u);

    const uint32_t cache_head = query_head / (query_heads / cache_heads);
    const uint32_t state_index = warp * query_heads + query_head;
    const uint64_t query_base = (uint64_t)state_index * head_width;
    const uint64_t state_base = query_base;
    float query_values[8];
    float accumulator[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t dimension = lane + 32u * j;
        query_values[j] = live_query && dimension < head_width
            ? gx_read_bf16(query, query_base + dimension) : 0.0f;
        accumulator[j] = live_query && in_acc != 0 && dimension < head_width
            ? in_acc[state_base + dimension] : 0.0f;
    }
    float maximum = live_query && in_max != 0 ? in_max[state_index] : -3.402823466e+38f;
    float sum = live_query && in_sum != 0 ? in_sum[state_index] : 0.0f;
    uint32_t reduction_width = 1u;
    while (reduction_width < head_width)
        reduction_width <<= 1u;
    if (live_query && lane == 0u)
        status[state_index] = valid_range ? 0u : 3u;

    for (uint32_t token = first_token; token < last_token; ++token) {
        if (thread == 0u) {
            const uint32_t logical_page = token / page_tokens;
            const uint32_t page_offset = token - logical_page * page_tokens;
            const int32_t physical_page = logical_page < logical_page_stride
                ? page_table[logical_page] : -1;
            const bool page_valid = physical_page >= 0 && (uint32_t)physical_page < physical_page_count;
            control[1] = page_valid
                ? (((uint64_t)(uint32_t)physical_page * page_tokens + page_offset) * cache_heads + cache_head) * head_width
                : 0xffffffffffffffffull;
        }
        __syncthreads();
        const uint64_t cache_base = control[1];
        const bool page_valid = cache_base != 0xffffffffffffffffull;
        for (uint32_t dimension = thread; dimension < head_width; dimension += blockDim.x) {
            cache_rows[dimension] = page_valid ? key_cache[cache_base + dimension] : 0u;
            cache_rows[256u + dimension] = page_valid ? value_cache[cache_base + dimension] : 0u;
        }
        __syncthreads();

        const bool active = valid_range && token >= start && token < end;
        if (active && page_valid) {
            float products[8];
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t dimension = lane + 32u * j;
                const float key = dimension < head_width
                    ? gs_attention_exact_bits_to_float((uint32_t)cache_rows[dimension] << 16u) : 0.0f;
                products[j] = GS_EXACT_FMUL(query_values[j], key);
            }
            if (reduction_width >= 256u) {
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j)
                    products[j] = GS_EXACT_FADD(products[j], products[j + 4u]);
            }
            if (reduction_width >= 128u) {
                products[0] = GS_EXACT_FADD(products[0], products[2]);
                products[1] = GS_EXACT_FADD(products[1], products[3]);
            }
            float reduced = reduction_width >= 64u
                ? GS_EXACT_FADD(products[0], products[1]) : products[0];
            for (uint32_t width = reduction_width >= 32u ? 16u : reduction_width >> 1u;
                 width > 0u; width >>= 1u) {
                const float partner = __shfl_down_sync(0xffffffffu, reduced, width);
                if (lane < width)
                    reduced = GS_EXACT_FADD(reduced, partner);
            }
            const float score = GS_EXACT_FMUL(__shfl_sync(0xffffffffu, reduced, 0), scale);
            const float next_maximum = score > maximum ? score : maximum;
            const float prior_argument = GS_EXACT_FADD(maximum, -next_maximum);
            const float token_argument = GS_EXACT_FADD(score, -next_maximum);
            const float exponent = gs_attention_exact_exp(lane < 16u ? prior_argument : token_argument);
            const float prior_weight = sum == 0.0f ? 0.0f : __shfl_sync(0xffffffffu, exponent, 0);
            const float token_weight = __shfl_sync(0xffffffffu, exponent, 16);
            maximum = next_maximum;
            sum = GS_EXACT_FMA(prior_weight, sum, token_weight);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t dimension = lane + 32u * j;
                const float value = dimension < head_width
                    ? gs_attention_exact_bits_to_float((uint32_t)cache_rows[256u + dimension] << 16u) : 0.0f;
                accumulator[j] = GS_EXACT_FMA(accumulator[j], prior_weight,
                    GS_EXACT_FMUL(value, token_weight));
            }
        } else if (active && lane == 0u) {
            status[state_index] = 2u;
        }
        __syncthreads();
    }

    if (!valid_range)
        return;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t dimension = lane + 32u * j;
        if (dimension >= head_width)
            continue;
        if (out_acc != 0)
            out_acc[state_base + dimension] = gx_canonical(accumulator[j]);
        if (output != 0) {
            const float normalized = sum > 0.0f ? GS_EXACT_FDIV(accumulator[j], sum) : 0.0f;
            gx_write_bf16(output, query_base + dimension, gx_canonical(normalized));
        }
    }
    if (lane == 0u && out_max != 0) {
        out_max[state_index] = maximum;
        out_sum[state_index] = gx_canonical(sum);
    }
}

// Operation 0x106: one block owns one (row, KV head), with one warp for each
// query head in the GQA group. Eight history rows are staged at a time. Every
// K/V BF16 is loaded once from global memory into shared memory, then consumed
// by all group warps. A full batch uses three block barriers (metadata ready,
// rows ready, readers finished), or 0.375 barriers per token; reductions remain
// warp-local and use the exact 0x104 operand pairing.
#define GX_EXACT_PACKED_STAGES 8u
extern "C" GX_GLOBAL void glyphshell_page_mapped_attention_exact_packed_bfloat16(
    const uint16_t* query,
    const uint16_t* key_cache,
    const uint16_t* value_cache,
    const uint16_t* direct_key,
    const uint16_t* direct_value,
    const int32_t* page_table,
    const uint32_t* row_requests,
    const uint32_t* history_lengths,
    const uint32_t* history_starts,
    const float* in_max,
    const float* in_sum,
    const float* in_acc,
    float* out_max,
    float* out_sum,
    float* out_acc,
    uint16_t* output,
    float* log_sum_exp,
    uint32_t* status,
    uint32_t request_count,
    uint32_t query_rows,
    uint32_t query_heads,
    uint32_t cache_heads,
    uint32_t head_width,
    uint32_t page_tokens,
    uint32_t logical_page_stride,
    uint32_t physical_page_count,
    float scale)
{
    GX_SHARED uint64_t staged_base[GX_EXACT_PACKED_STAGES];
    GX_SHARED uint32_t staged_valid[GX_EXACT_PACKED_STAGES];
    GX_SHARED uint16_t staged_key[GX_EXACT_PACKED_STAGES][256];
    GX_SHARED uint16_t staged_value[GX_EXACT_PACKED_STAGES][256];

    const uint32_t row = blockIdx.x;
    const uint32_t cache_head = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t group = query_heads / cache_heads;
    const uint32_t query_head = cache_head * group + warp;
    if (row >= query_rows || cache_head >= cache_heads || query_head >= query_heads || head_width > 256u)
        return;

    const uint32_t state_index = row * query_heads + query_head;
    const uint32_t request = row_requests[row];
    if (request >= request_count) {
        if (lane == 0u)
            status[state_index] = 1u;
        return;
    }
    const uint32_t history = history_lengths[request];
    const uint32_t start = history_starts != 0 ? history_starts[request] : 0u;
    if (start > history) {
        if (lane == 0u)
            status[state_index] = 3u;
        return;
    }

    const uint64_t query_base = ((uint64_t)row * query_heads + query_head) * head_width;
    const uint64_t state_base = (uint64_t)state_index * head_width;
    float query_values[8];
    float accumulator[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t dimension = lane + 32u * j;
        query_values[j] = dimension < head_width ? gx_read_bf16(query, query_base + dimension) : 0.0f;
        accumulator[j] = in_acc != 0 && dimension < head_width ? in_acc[state_base + dimension] : 0.0f;
    }

    float maximum = in_max != 0 ? in_max[state_index] : -3.402823466e+38f;
    float sum = in_sum != 0 ? in_sum[state_index] : 0.0f;
    uint32_t reduction_width = 1u;
    while (reduction_width < head_width)
        reduction_width <<= 1u;
    if (lane == 0u)
        status[state_index] = 0u;

    for (uint32_t batch = start; batch < history; batch += GX_EXACT_PACKED_STAGES) {
        const uint32_t remaining = history - batch;
        const uint32_t stage_count = remaining < GX_EXACT_PACKED_STAGES ? remaining : GX_EXACT_PACKED_STAGES;

        if (threadIdx.x < stage_count) {
            const uint32_t token = batch + threadIdx.x;
            const uint32_t logical_page = token / page_tokens;
            const uint32_t page_offset = token - logical_page * page_tokens;
            const int32_t physical_page = logical_page < logical_page_stride
                ? page_table[(uint64_t)request * logical_page_stride + logical_page]
                : -1;
            const bool valid = physical_page >= 0 && (uint32_t)physical_page < physical_page_count;
            staged_valid[threadIdx.x] = valid ? 1u : 0u;
            staged_base[threadIdx.x] = valid
                ? (((uint64_t)(uint32_t)physical_page * page_tokens + page_offset) * cache_heads + cache_head) * head_width
                : 0u;
        }
        __syncthreads();

        const uint32_t staged_elements = stage_count * head_width;
        for (uint32_t index = threadIdx.x; index < staged_elements; index += blockDim.x) {
            const uint32_t stage = index / head_width;
            const uint32_t dimension = index - stage * head_width;
            if (staged_valid[stage] != 0u) {
                staged_key[stage][dimension] = key_cache[staged_base[stage] + dimension];
                staged_value[stage][dimension] = value_cache[staged_base[stage] + dimension];
            } else {
                staged_key[stage][dimension] = 0u;
                staged_value[stage][dimension] = 0u;
            }
        }
        __syncthreads();

        for (uint32_t stage = 0u; stage < stage_count; ++stage) {
            float products[8];
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const uint32_t dimension = lane + 32u * j;
                const float key = dimension < head_width
                    ? gx_read_bf16(&staged_key[stage][0], dimension)
                    : 0.0f;
                products[j] = GS_EXACT_FMUL(query_values[j], key);
            }
            if (reduction_width >= 256u) {
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j)
                    products[j] = GS_EXACT_FADD(products[j], products[j + 4u]);
            }
            if (reduction_width >= 128u) {
                products[0] = GS_EXACT_FADD(products[0], products[2]);
                products[1] = GS_EXACT_FADD(products[1], products[3]);
            }
            float reduced = reduction_width >= 64u
                ? GS_EXACT_FADD(products[0], products[1])
                : products[0];
            for (uint32_t width = reduction_width >= 32u ? 16u : reduction_width >> 1u;
                 width > 0u; width >>= 1u) {
                const float partner = __shfl_down_sync(0xffffffffu, reduced, width);
                if (lane < width)
                    reduced = GS_EXACT_FADD(reduced, partner);
            }
            const float score = GS_EXACT_FMUL(__shfl_sync(0xffffffffu, reduced, 0), scale);

            if (staged_valid[stage] != 0u) {
                const float next_maximum = score > maximum ? score : maximum;
                const float prior_argument = GS_EXACT_FADD(maximum, -next_maximum);
                const float token_argument = GS_EXACT_FADD(score, -next_maximum);
                const float exponent = gs_attention_exact_exp(lane < 16u ? prior_argument : token_argument);
                const float prior_weight = sum == 0.0f ? 0.0f : __shfl_sync(0xffffffffu, exponent, 0);
                const float token_weight = __shfl_sync(0xffffffffu, exponent, 16);
                maximum = next_maximum;
                sum = GS_EXACT_FMA(prior_weight, sum, token_weight);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t dimension = lane + 32u * j;
                    const float value = dimension < head_width
                        ? gx_read_bf16(&staged_value[stage][0], dimension)
                        : 0.0f;
                    accumulator[j] = GS_EXACT_FMA(accumulator[j], prior_weight,
                        GS_EXACT_FMUL(value, token_weight));
                }
            } else if (lane == 0u) {
                status[state_index] = 2u;
            }
        }
        __syncthreads();
    }

    if (direct_key != 0 && direct_value != 0) {
        const uint64_t direct_base = ((uint64_t)row * cache_heads + cache_head) * head_width;
        for (uint32_t dimension = threadIdx.x; dimension < head_width; dimension += blockDim.x) {
            staged_key[0][dimension] = direct_key[direct_base + dimension];
            staged_value[0][dimension] = direct_value[direct_base + dimension];
        }
        __syncthreads();

        float products[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t dimension = lane + 32u * j;
            const float key = dimension < head_width ? gx_read_bf16(&staged_key[0][0], dimension) : 0.0f;
            products[j] = GS_EXACT_FMUL(query_values[j], key);
        }
        if (reduction_width >= 256u) {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j)
                products[j] = GS_EXACT_FADD(products[j], products[j + 4u]);
        }
        if (reduction_width >= 128u) {
            products[0] = GS_EXACT_FADD(products[0], products[2]);
            products[1] = GS_EXACT_FADD(products[1], products[3]);
        }
        float reduced = reduction_width >= 64u
            ? GS_EXACT_FADD(products[0], products[1])
            : products[0];
        for (uint32_t width = reduction_width >= 32u ? 16u : reduction_width >> 1u;
             width > 0u; width >>= 1u) {
            const float partner = __shfl_down_sync(0xffffffffu, reduced, width);
            if (lane < width)
                reduced = GS_EXACT_FADD(reduced, partner);
        }
        const float score = GS_EXACT_FMUL(__shfl_sync(0xffffffffu, reduced, 0), scale);
        const float next_maximum = score > maximum ? score : maximum;
        const float prior_argument = GS_EXACT_FADD(maximum, -next_maximum);
        const float token_argument = GS_EXACT_FADD(score, -next_maximum);
        const float exponent = gs_attention_exact_exp(lane < 16u ? prior_argument : token_argument);
        const float prior_weight = sum == 0.0f ? 0.0f : __shfl_sync(0xffffffffu, exponent, 0);
        const float token_weight = __shfl_sync(0xffffffffu, exponent, 16);
        maximum = next_maximum;
        sum = GS_EXACT_FMA(prior_weight, sum, token_weight);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t dimension = lane + 32u * j;
            if (dimension < head_width)
                accumulator[j] = GS_EXACT_FMA(accumulator[j], prior_weight,
                    GS_EXACT_FMUL(gx_read_bf16(&staged_value[0][0], dimension), token_weight));
        }
    }

#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const uint32_t dimension = lane + 32u * j;
        if (dimension >= head_width)
            continue;
        if (out_acc != 0)
            out_acc[state_base + dimension] = gx_canonical(accumulator[j]);
        if (output != 0) {
            const float normalized = sum > 0.0f ? GS_EXACT_FDIV(accumulator[j], sum) : 0.0f;
            gx_write_bf16(output, query_base + dimension, gx_canonical(normalized));
        }
    }
    if (lane == 0u) {
        if (out_max != 0) {
            out_max[state_index] = maximum;
            out_sum[state_index] = gx_canonical(sum);
        }
        if (log_sum_exp != 0)
            log_sum_exp[state_index] = sum > 0.0f
                ? GS_EXACT_FADD(maximum, gx_log(sum))
                : -3.402823466e+38f;
    }
}
#undef GX_EXACT_PACKED_STAGES

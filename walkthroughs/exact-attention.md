# Exact page-mapped attention: make the arithmetic portable

**The problem.** A KV cache can live in physical pages rather than one continuous history buffer. An attention kernel must translate logical token positions through a page table. This implementation also needs a running attention state that can be continued across CPU and GPU work without changing the FP32 operation order.

## Follow a history token

The [base kernel](../native/attention/src/inference_exact_attention.cu#L95) assigns a block to a query row and head. For each history token it:

1. Converts the token position to a logical page and offset, then reads the physical page from the request's page table.
2. Loads BF16 query and key values, multiplies in FP32, and reduces the dot product in a fixed tree.
3. Updates a running maximum `m`, softmax sum `l`, and value accumulator using the [exact exponent routine](../native/common/glyphshell_attention_exact_exp.h#L110).
4. Optionally processes a direct key/value token, then writes a BF16 output and, when requested, the unnormalized FP32 running state.

The per-token state update lives in [`gx_exact_step`](../native/attention/src/inference_exact_attention.cu#L70). Explicit multiply, add, fused multiply-add, and divide operations pin the arithmetic sequence. The file's CMake rule also gives this translation unit explicit floating-point flags. NaNs are canonicalized at stores. The optional `log_sum_exp` output uses an approximate logarithm and is outside the exact continuation contract.

## Why the second variant matters

The [warp-oriented variant](../native/attention/src/inference_exact_attention.cu#L241) gives one warp a row/head pair. It keeps query and accumulator values in registers, folds the upper levels of the 256-element reduction tree locally, and uses shuffles for the remaining levels. The aim is to keep the same arithmetic pairing with less per-token block synchronization. This collection does not attach a performance number to that variant.

The source shows how a running state can be continued across a device boundary. This packet does not include a passing GPU equivalence or speed result for the attention kernel; see the [results record](../RESULTS.md) for the claim boundary.

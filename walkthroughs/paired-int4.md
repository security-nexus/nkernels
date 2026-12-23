# Paired INT4 matmul: fewer threads, same answer

**The problem.** A TensorRT projection consumes HALF activations and compact, group-scaled INT4 weights. The earlier scalar CUDA implementation assigned 256 logical lanes to each output. Pairing adjacent weights offers a smaller physical thread block, but changing the accumulation tree can change the output bits.

## Follow one output

1. **Choose the work.** The [launch](../native/tensorrt/glyphshell_matmul_nbits_kernel.cuh#L58) creates a two-dimensional grid: one block for each output row and token, with 128 threads per block.
2. **Load a pair.** In the [kernel loop](../native/tensorrt/glyphshell_matmul_nbits_kernel.cuh#L30), a thread reads one byte containing two four-bit codes, one group scale, and a `half2` activation pair. Each code has the format's offset of eight removed before multiplication.
3. **Keep two histories.** The low and high products enter separate FP32 accumulators. A thread therefore stands in for *two* of the original logical lanes without merging their sums early.
4. **Rebuild the original tree.** The [shared reduction](../native/tensorrt/glyphshell_matmul_nbits_kernel.cuh#L46) places those two sums into adjacent positions of a 256-value array, then reduces at strides 128, 64, down to 1. The result is rounded once to HALF for output.

```text
packed byte + scale + HALF2 activation
          ↓
128 threads × 2 separate FP32 sums
          ↓
256-position shared reduction
          ↓
one HALF output for (token, row)
```

This is a useful example of performance work constrained by numerical compatibility. The [V2](../native/tensorrt/glyphshell_matmul_nbits_plugin.cu) and [V3](../native/tensorrt/glyphshell_matmul_nbits_plugin_v3.cu) TensorRT plugins call the same kernel, so the implementations cannot drift independently.

## What the measurement says

Both TensorRT plugin versions matched the scalar CUDA baseline bit for bit across 26 cases each. On an RTX 3070 Ti, the five measured single-token projection shapes had **45.5–51.8% lower kernel medians** for V2. The timed section excludes copies and allocation; it does not measure a full model. See the [results record](../RESULTS.md) for the shape-by-shape timings and test conditions.

![Glyphshell.NativeKernels release card](assets/release-card.png)

# Native GPU kernels

Three CUDA implementations from Glyphshell, presented with the code and a short explanation of each design.

| Explore | Engineering idea | Code |
| --- | --- | --- |
| [Paired INT4 matmul](walkthroughs/paired-int4.md) | Pair packed weights in 128 threads while preserving the original FP32 reduction tree. | [CUDA kernel](native/tensorrt/glyphshell_matmul_nbits_kernel.cuh) |
| [Grouped Q4/Q5 projection](walkthroughs/grouped-q4-q5.md) | Decode group-64 weights once and reuse them across a tile of tokens. | [CUDA kernels](native/quantization/grouped_qgemv.cu) |
| [Page-mapped attention](walkthroughs/exact-attention.md) | Follow paged KV history with explicitly ordered FP32 operations. | [CUDA kernels](native/attention/src/inference_exact_attention.cu) |

## Engineering skills on display

This is the native inference work I can build and explain:

- **CUDA and SIMD programming.** I use warp shuffles, shared-memory reductions, and paired `half2` loads on the GPU, plus AVX2/FMA intrinsics in the [CPU projection path](native/quantization/grouped_qgemv_cpu.cpp).
- **Low-bit inference kernels.** I decode packed INT4, Q4, and Q5 weights with group scales and reuse decoded weights across token tiles. See the [paired INT4](walkthroughs/paired-int4.md) and [grouped Q4/Q5](walkthroughs/grouped-q4-q5.md) walkthroughs.
- **Numerical control during optimization.** I change the thread mapping while preserving the INT4 kernel's FP32 reduction tree, and spell out the FP32 operation order for [attention continuation](walkthroughs/exact-attention.md).
- **Paged memory and stateful attention.** I map logical KV positions to physical pages and carry a running attention state across work segments in the [attention kernel](native/attention/src/inference_exact_attention.cu).
- **Native runtime integration.** I connect kernels to [TensorRT V2](native/tensorrt/glyphshell_matmul_nbits_plugin.cu) and [V3](native/tensorrt/glyphshell_matmul_nbits_plugin_v3.cu) plugins, a [C ABI](native/abi/glyphshell_runtime_abi.h), and independent [CMake builds](BUILDING.md).
- **Hardware qualification.** I check output bits and report scoped device timings: the measured paired INT4 kernel delivers **1.83–2.07×** speedups across five single-token projection shapes on an RTX 3070 Ti. The [results record](RESULTS.md) gives the test conditions.

## Measured INT4 result

On an RTX 3070 Ti, the paired TensorRT INT4 kernel reduced single-token device median time by **45.5–51.8%** against a scalar CUDA baseline across five projection shapes. Both plugin versions matched the baseline output bit for bit in 26 cases each. The [results record](RESULTS.md) gives the timings and measurement scope.

![Recorded paired INT4 CUDA kernel timings](assets/kernel-performance.png)

## Explore the packet

- [Model card](MODEL_CARD.md): design themes, results, and intended use.
- [About](ABOUT.md): why these examples belong together.
- [Walkthroughs](walkthroughs/paired-int4.md): start with the INT4 kernel, then follow the links to the other two.
- [Building](BUILDING.md): CUDA and TensorRT requirements.
- [Results](RESULTS.md): a concise qualification record for the published performance claim.

Source: Glyphshell. License: [Glyphshell.NativeKernels Public License 1.0](LICENSE); commercial use requires a separate written license under its terms.

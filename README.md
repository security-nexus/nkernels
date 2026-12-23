![Glyphshell.NativeKernels release card](assets/release-card.png)

# Native GPU kernels

Three CUDA implementations from Glyphshell, presented with the code and a short explanation of each design.

| Explore | Engineering idea | Code |
| --- | --- | --- |
| [Paired INT4 matmul](walkthroughs/paired-int4.md) | Pair packed weights in 128 threads while preserving the original FP32 reduction tree. | [CUDA kernel](native/tensorrt/glyphshell_matmul_nbits_kernel.cuh) |
| [Grouped Q4/Q5 projection](walkthroughs/grouped-q4-q5.md) | Decode group-64 weights once and reuse them across a tile of tokens. | [CUDA kernels](native/quantization/grouped_qgemv.cu) |
| [Page-mapped attention](walkthroughs/exact-attention.md) | Follow paged KV history with explicitly ordered FP32 operations. | [CUDA kernels](native/attention/src/inference_exact_attention.cu) |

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

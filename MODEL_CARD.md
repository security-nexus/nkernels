![Glyphshell.NativeKernels release card](assets/release-card.png)

# Glyphshell.NativeKernels

CUDA kernels for packed matrix projection and page-mapped attention. This collection makes the layout, thread mapping, and numerical choices inspectable without the surrounding model engine.

| Area | Entry point | Output |
| --- | --- | --- |
| TensorRT INT4 matmul | [`matmulNBitsPairedFp16Kernel`](native/tensorrt/glyphshell_matmul_nbits_kernel.cuh#L16) | HALF projection from packed INT4 weights and HALF activations |
| Grouped Q4/Q5 projection | [`grouped_qgemv_group64_kernel`](native/quantization/grouped_qgemv.cu#L119), [`grouped_qgemm_group64_kernel`](native/quantization/grouped_qgemv.cu#L192) | FP32 or BF16 output for single vectors and token tiles |
| Page-mapped attention | [`glyphshell_page_mapped_attention_exact_bfloat16`](native/attention/src/inference_exact_attention.cu#L95) | BF16 attention output and optional FP32 continuation state |

## Design themes

**Work with the representation.** INT4, Q4, and Q5 weights stay packed until the consuming threads decode them. The grouped projection reuses decoded weights across a token tile.

**Keep arithmetic intentional.** The paired INT4 kernel uses 128 physical threads while retaining the original 256-lane FP32 reduction tree. The attention kernel fixes the order of FP32 operations so a running state can be continued across devices.

**Make memory layout visible.** Attention follows logical KV positions through a physical page table, with no contiguous-history requirement.

## Results at a glance

The paired INT4 TensorRT kernel's single-token device medians were **45.5–51.8% lower** than a scalar CUDA baseline across five projection shapes on an RTX 3070 Ti. Both plugin versions matched the baseline output bit for bit over 26 cases each. The [results record](RESULTS.md) gives the timings and test conditions. No speed result is presented for the Q4/Q5 or attention kernels in this packet.

![Recorded paired INT4 CUDA kernel timings](assets/kernel-performance.png)

## Intended use

Read, build, and adapt these kernels as examples of CUDA inference engineering. The [walkthroughs](README.md) explain the code paths, and [build instructions](BUILDING.md) list the CUDA, TensorRT, and compiler requirements. This repository does not include model weights or a complete model runner.

## Source and license

The INT4 source is the version used for the included measurement. The Q4/Q5 and attention implementations are later source snapshots; this packet makes no measurement or qualification claim for those exact copies. Original project: Glyphshell License: [Glyphshell.NativeKernels Public License 1.0](LICENSE); commercial use requires a separate written license under its terms.

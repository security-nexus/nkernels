# About the collection

These three kernels show how data representation shapes GPU work. Packed weights change the memory access pattern; a reduction tree controls numerical results; a page table lets attention traverse history without a contiguous KV allocation.

- **Paired INT4 matmul** reads two four-bit values per thread while preserving the original 256-lane reduction order. TensorRT V2 and V3 plugin callers and a focused native specification are included.
- **Grouped Q4/Q5 projection** reuses decoded group-64 weights across up to 16 token rows. The source also contains a single-vector path.
- **Page-mapped attention** keeps its FP32 operations in a specified order and can accept an existing running attention state. A second variant uses a warp per row and head.

The [walkthroughs](README.md) lead directly to the relevant code. [RESULTS.md](RESULTS.md) records the measured INT4 result and its test conditions. This repository is a source showcase; it does not include model weights or a complete inference engine.

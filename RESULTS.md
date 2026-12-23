# Recorded results

## Paired TensorRT INT4 matmul

The production V2 paired kernel was compared with a scalar CUDA kernel on an NVIDIA GeForce RTX 3070 Ti (SM86), CUDA 12.9, and TensorRT 10.16.1. Inputs were deterministic and synthetic. Each number below is the device-time median of 31 interleaved samples for one token; copies, allocation, and warmup were outside the timed section. Bars in the [graphic](assets/kernel-performance.png) are normalized within each shape.

| Projection shape | Scalar baseline | Paired kernel | Speedup |
| --- | ---: | ---: | ---: |
| 9,216 × 3,072 | 166.14 µs | 82.94 µs | 2.00× |
| 3,072 × 3,072 | 55.55 µs | 30.30 µs | 1.83× |
| 8,192 × 3,072 | 146.18 µs | 73.06 µs | 2.00× |
| 3,072 × 8,192 | 135.17 µs | 71.94 µs | 1.88× |
| 32,064 × 3,072 | 558.59 µs | 269.31 µs | 2.07× |

Both V2 and V3 TensorRT plugins passed 26 correctness cases each. Across 4,505,127 outputs per plugin, every result matched the scalar CUDA baseline bit for bit. Selected outputs were also compared with an independent FP64 dot product within a stated rounding tolerance. The second hardware invocation passed the same correctness suite. These results measure kernels, not full-model throughput.

## Other kernels

The grouped Q4/Q5 and attention implementations are included as code examples. The historical Q4/Q5 comparisons were bound to earlier binaries, and this packet has no measured speed or passing GPU equivalence record for the included attention source. No performance claim is made for either source snapshot.

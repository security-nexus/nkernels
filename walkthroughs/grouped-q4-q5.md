# Grouped Q4/Q5: reuse decoded weights across tokens

**The problem.** A packed quantized matrix saves storage, but each projection must unpack codes and apply group scales. During prompt processing, several tokens use the same weights. Repeating that decode for every token leaves reuse on the table.

## The packed layout

The [group-64 single-vector kernel](../native/quantization/grouped_qgemv.cu#L119) treats each group as one FP16 scale followed by 64 packed Q4 or Q5 codes. One warp handles a group. Each lane takes a pair of weights and a BF16 activation pair; the Q4 path reads two nibbles from one byte, while Q5 uses the bit extractor. The codes are centered at 7 for Q4 or 15 for Q5 before scaling.

For a single vector, lanes reduce their pair sums within the warp, then the block combines warp totals. The output can be FP32 or BF16.

## The multi-token path

The [grouped GEMM kernel](../native/quantization/grouped_qgemv.cu#L192) keeps decoded weights in local arrays and applies them to a tile of prompt tokens. The current `BatchTokenTile` is 16. Eight lanes represent the original 32-lane group's work: the larger-distance additions happen locally, followed by subgroup shuffles. The remaining group-slot totals meet in shared memory.

This design couples two goals: reuse each packed weight across tokens and preserve the intended summation order. The token-tail guard handles a tile that is not completely filled. A separate [split-partial reducer](../native/quantization/grouped_qgemv.cu#L313) supports one specialized launch path.

```text
group-64 Q4/Q5 bytes + FP16 scale
               ↓ decode once
        local weight pairs
               ↓ apply to up to 16 BF16 token rows
        per-token FP32 reductions
               ↓
       FP32 or BF16 output
```

The [results record](../RESULTS.md) distinguishes the measured INT4 kernel from this source example. No speed or numerical-equivalence claim is made for the included Q4/Q5 snapshot.

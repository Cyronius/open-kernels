# bert_fused: a BERT encoder in one NPU dispatch

This design runs every layer of a post-norm BERT embedding model on the cores of the XDNA2 NPU in one
dispatch. It serves all-MiniLM-L6-v2 (width 384, 6 layers, mean pooling, 256 tokens), BGE-small-en-v1.5
(width 384, 12 layers), BGE-base-en-v1.5 (width 768, 12 layers) and BGE-large-en-v1.5 (width 1024, 24
layers; the BGE models use CLS pooling and 512 tokens) from their Q8_0 GGUFs. The models have an FFN of
four times the width and erf GELU; a core holds eight token rows. Width 384 takes 256 tokens a dispatch
on 32 cores, widths 768 and 1024 take 128 tokens on 16 cores (see Wide). Longer inputs run as slots (see
Slots).

The host does tokenization, the embedding gather (word + position + type), pooling and the unit norm.
Everything between runs on the cores: the input LayerNorm, all projections, attention, GELU, residuals
and both LayerNorms of each layer.

| File | What |
|---|---|
| `bert_design.py` | IRON design for 256 tokens: streams, buffers, the runtime sequence |
| `bert_slots.py` | IRON design for 512 tokens: two slots take turns on the cores |
| `bert_fused.h`, `bf_*.cc`, `bs_*.cc` | AIE kernels (`bf_` for 256 tokens, `bs_` for slots); they use `open_kernels/include/vecmath.h` |
| `bert_wide.py`, `bert_wide_slots.py` | IRON designs for widths 768 and 1024: 128 tokens, and two or four 128-token slots |
| `bert_wide.h`, `bw_*.cc`, `bws_*.cc` | AIE kernels for widths 768 and 1024 |
| `gelu_lut.py`, `gelu_lut.h` | The erf GELU table and its generator (`--check` verifies the header) |
| `build.py` | Compile to `build/` (6 layers) or `build_<tag>/`; `--export DIR` writes the worker's design folder |
| `bert_ref.py` | CPU model of the arithmetic, the weight packer and the buffer layouts (NumPy) |
| `pack.py` | Q8_0 GGUF to `weights.bin` and `model.npz` for `check.py` |
| `bert_npu.py`, `check.py` | Development host through pyxrt; NPU against the CPU model and publisher vectors |
| `npu_offload/bert_fused/bert_fused_host.hpp` | Production host, used by `utilities/bert-embeddings/npue_worker.cpp` |

## Build and run (Windows, mlir-aie 1.4.2)

```sh
source .plans/bert/iron_env.sh
python open_kernels/designs/bert_fused/build.py --export DESIGN            # MiniLM, 6 layers
python open_kernels/designs/bert_fused/build.py --layers 12 --export DESIGN12   # BGE-small to 256 tokens
python open_kernels/designs/bert_fused/build.py --layers 12 --slots 2 --export DESIGN512   # to 512 tokens
python open_kernels/designs/bert_fused/build.py --wide --layers 12 [--slots 2|4] --export DESIGN   # BGE-base
python open_kernels/designs/bert_fused/build.py --wide --width 1024 --layers 24 [--slots 2|4] --export DESIGN   # BGE-large
python open_kernels/designs/bert_fused/pack.py model.gguf PACKED            # needs gguf
python open_kernels/designs/bert_fused/check.py --packed PACKED --cases cases.npz
```

The embedding worker selects this route when its design folder has `bert_fused/design.json`.
`utilities/bert-embeddings/pack_gguf.py` then writes one `.npue` with the weight stream, the embedding
tables and the vocabulary. Phlegm needs no option beyond `--embed-design DESIGN`. BGE-small uses the
512-token graph as its full design and the 256-token graph as its short tier (`--embed-short-design`);
both read one pack.

## Dataflow

A dispatch carries one 256-token slot. Core `4 * column + row` holds tokens `8 * core .. + 7`. Two
broadcast streams of 4096-byte elements feed each half of the array (shim columns 0 and 1 for columns
0-3, 4 and 5 for columns 4-7). A core consumes element pairs, one element from each stream.

- Preamble, 26 pairs (`bf_pre`): the mask packet (an int32 segment ID per token), the half's input
  states in 24 pairs (each core keeps its own 12,288 bytes), then the input LayerNorm's parameters.
- A layer, 338 pairs (`bf_step`): K, V and Q (24 pairs each), attention (48), the output projection (24),
  the first LayerNorm (1), four FFN groups of 24 up and 24 down pairs, the second LayerNorm (1).
- K and V leave each core in one 6,912-byte packet after step 49, cross the cores through DDR, and
  come back on all four streams: a head's 256 keys are eight elements of four cores' K and V.
- After the last layer each core sends its final states in two packets.

The weight stream is one element for the input LayerNorm and 290 elements of 8,192 bytes a layer:
14.3 MB for MiniLM, 28.5 MB for BGE-small.

Segments: a token attends only to tokens with its own nonzero segment ID, so several texts share a
dispatch. The host puts each text on whole cores and gives the spare rows of its last core a segment of
their own with zero states. With that, a text's vector is bit-identical at any core offset and with any
neighbours.

## Slots (inputs over 256 tokens)

Sixteen token rows a core do not fit the 64 KB of data memory. `bert_slots.py` keeps eight rows a core
and gives the cores to one 256-token slot at a time, with the slots' states in DDR between phases:

- Phase 0, per layer and slot: load the slot's states (stream A only: a control element, 48 elements of
  states, the input LayerNorm's parameters), compute K and V, drain them.
- Phase 1, per layer and slot: load the states again, compute Q, attend over the K and V of both slots
  (16 elements a head), run the rest of the layer, and drain the new states to the same place.

The control element carries the slot number, a first-layer flag (the input LayerNorm runs in both
phases of layer 0) and the 512 segment IDs. The mask bias is computed per attention element from the
segment IDs (`bias_element`), because a table for 512 keys does not fit. The states buffer is
`[slot][core][13,824]`: a core's 12,288 bytes in its own layout, then padding to two output packets. The
host writes the embedding sums there and reads the final states from the same place. The weight stream
is the same file: a layer's K and V elements go out once per slot, and so do the others.

## Wide (widths 768 and 1024)

A core's states at width 768 take 24,576 bytes, and the states, codes, K/V packet and streams of eight
rows do not fit 64 KB. `bert_wide.py` computes on 16 cores (rows 2 and 4 of each column) and puts each
core's states, codes and attention work in the data memory of its north neighbour, which has no worker
(`Buffer(..., tile=Tile(c, row + 1))`). The kernels (`bert_wide.h`) keep the eight-row layouts with 96
chunks, and differ from the width-384 kernels in these points:

- A weight packet of 8 output channels is an element pair: K blocks 0 to 63 in the first element, K
  blocks 64 to 95 in the second with the bias at byte 3072 and the scale at 3328. A step is one packet.
- A LayerNorm is a pair: gamma hi and lo (bf16) in one element, beta in the other.
- A head is 64 wide (eight chunks, 1,152 bytes of a core's 13,824-byte output packet), and a K/V element
  holds two cores (2,048 bytes each), so attention takes 16 keys an element.
- The layer plan is a list of segments, not a table of steps (1,202 steps a layer).
- The final states leave in the cores' own layout in two packets.

`bert_wide_slots.py` runs two or four 128-token slots like `bert_slots.py`; both phases start with the
input LayerNorm's pair, which acts in the first layer only. The weight stream is 113.5 MB for BGE-base.

Width 1024 (16 heads, 128 chunks) is the same graph with build options. Its weight packet fills the
element pair, so each projection starts with a pair of all its biases (fp32) and scales (bf16). The core
copies them to a 6,144-byte cache and broadcasts a packet's eight values over the token rows. The states
take 32,768 bytes a core and the output packet 18,432. The weight stream is 304.8 MB for BGE-large.

## Layouts and formats

- Activations: `[k/8][t][8]`, 8-channel chunks of the 8 token rows (64 values a chunk). This is the A or
  C layout of an 8 x 8 x 8 matrix product.
- Codes (`quant`): a token's values as 16-bit codes `c = round(x / 2^e)` in two int8 digits,
  `c = 256 hi + lo`. A chunk is 128 bytes, `[hi][t][8]` then `[lo][t][8]`. The scale exponent is
  `e = exponent(max |x|) - 14`, plus 1 when the mantissa would round past 32512. `hi` rounds `c / 256` half
  to even and `lo` saturates at 127. The GELU outputs and the attention outputs are quantized in place.
- Patterns: `quant` also writes, per token, the bits of `1.5 * 2^(23 + e)` and `1.5 * 2^(31 + e)`. Adding
  a pattern to an int32 sum and reading the result as fp32 gives the constant plus the scaled sum, exactly,
  while the sum is under 2^22. The packer keeps a row's sum of |codes| under 2^15 for that.
- Weight packet (4,096 bytes, 8 output channels): the byte at `(kb, k, n)` is the int8 weight of input
  channel `8 kb + k` for output `n` (a B operand a K block). The bias (fp32) is at byte 3072 and the row
  scale (bf16) at 3328, each `[t][8]`. An FFN group's down columns have row scales of their own.
- LayerNorm packet: gamma as bf16 hi and lo halves at bytes 0 and 768, beta (fp32) at 2048.
- K/V head slot (576 bytes of the output packet): K mantissas `[chunk][64]` at 0, V transposed at 256,
  their exponents at 512 and 544. K blocks run along the head dimension, V blocks along the tokens.
- Output packet: half `h` carries the core's tokens `4h .. 4h + 3`, `[4][384]` fp32.

## Arithmetic

- Projections: int8 weights with one bf16 scale per output row, on `mac_8x8_8x8` with a hi and a lo
  accumulator. `y = bias + sum * scale`.
- Attention: Q, K, V and the probabilities are bfp16 (8-bit mantissas, 8 values share an exponent) on
  `mac_8x8_8x8T`. Softmax runs online in base 2 with a running maximum per row.
- GELU: 128 linear pieces over [-8, 8) on the bf16 input, worst error 8.1e-4.
- LayerNorm and residuals: fp32, products from bf16 hi/lo halves.

## Measured (Strix Point, Ryzen AI 9 HX PRO 370, Windows 26200, NPU driver 32.0.20102.3930, 2026-11-29)

Cosine of NPU vectors to the publisher FP32 model, weights from the Q8_0 GGUF:

| Model | Texts | Minimum | Mean | Dispatch |
|---|---:|---:|---:|---:|
| all-MiniLM-L6-v2 | 46 (13 to 256 tokens) | 0.99899 | 0.99927 | 1.26 ms |
| BGE-small-en-v1.5 | 43 (13 to 256 tokens) | 0.99966 | 0.99976 | 2.6 to 3.1 ms |
| BGE-small-en-v1.5, two slots | 30 (27 to 512 tokens) | 0.99966 | 0.99974 | 7.9 to 8.5 ms |
| BGE-base-en-v1.5 | 24 (27 to 128 tokens) | 0.99964 | 0.99972 | 6.2 to 7.0 ms |
| BGE-base-en-v1.5, four slots | 26 (27 to 512 tokens) | 0.99947 | 0.99967 | 35.2 to 35.9 ms |
| BGE-large-en-v1.5 | 16 (16 to 128 tokens) | 0.99968 | 0.99973 | 18.9 ms |
| BGE-large-en-v1.5, four slots | 22 (16 to 512 tokens) | 0.99955 | 0.99970 | 101.5 ms |

The NPU agrees with the CPU model at cosine 0.99996. The numerical model gave these mean cosines for
MiniLM, one step at a time on 60 texts: int8 row weights 0.99946, int8 activations 0.99701, 16-bit
activations 1.00000, bfp16 attention 0.99988, the GELU table 0.999997.

Timing of one MiniLM dispatch with fixed inputs (Arbiter `--measure`): 1.26 to 1.31 ms, against 1.01 to
1.04 ms with every kernel stubbed (`build.py --stub all`). The weight stream is the floor.

Budgets (6 layers): program 14,048 of 16,384 bytes; data memory has 2,188 bytes free (stack 2,304,
broadcast buffers 16,384, tables 4,788). The two-slot graph: program 14,304 bytes, instruction stream
299 KB for 12 layers.

## What did not work

- int8 activations (the ternary design's choice): with the other steps, minimum cosine 0.9939 and mean
  0.9962 to the publisher model. The query, key and value inputs lose the most.
- One score maximum per core: BGE-small has rows 136 log2 units under their core's maximum. Their sums
  fell under the reciprocal's 1e-20 floor and their attention output was lost (minimum cosine 0.9975).
- `aie::max` on fp32 vectors for the row maxima: negative scores are not ordered (cosine 0.1). bf16
  vector maxima are correct.
- Leaving the rounding mode to the first projection: the input LayerNorm of the first dispatch after a
  load then used the reset mode, and that dispatch differed from the next ones.
- Column equalization and calibrated bias correction of the int8 weights: no gain in the numerical model.

## Open

- Nomic and GTE (width 768): a gated FFN and rotary positions on Q and K; in the host the XLM-R
  tokenizer and sparse head (GTE), the prompts and Matryoshka widths (Nomic).
- The stream holds 640 unused bytes a weight packet, and the K/V come back to all cores (2.4 MB a
  dispatch for MiniLM).
- Pooling on the cores, and int8 embedding tables on the host (the fp32 word table is 47 MB).

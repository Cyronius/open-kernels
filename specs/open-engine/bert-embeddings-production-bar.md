# BERT embedding production audit

This audit covers the six encoders in [OFLM #240](https://github.com/Atomic-Germ/OpenFlowLM-Next/issues/240).
The OFLM inference entry point is `oflm serve --embed 1 --embeddingmodel TAG`.
`oflm bench-embed TAG` reports encoder latency and throughput across batch sizes.
The Phlegm development route uses `phlegm serve --embed-model PACK --embed-worker EXE
--embed-design DIR [--embed-attention DIR]`.
`phlegm bench embed` uses the same resident adapter. Its JSON records exact
fixture token counts, worker latency with IPC, median throughput, machine
metadata and artifact hashes. HTTP remains separately measured with
`utilities/bert-embeddings/check.py`.

## Production bar

| Gate | Evidence and remaining work |
|---|---|
| Block execution | Every layer runs its four projections as NPU streams of one resident xclbin, with batch tiers. Phlegm routes each request to the smallest length tier that fits: MiniLM 64/256, BGE 64/512, Nomic and GTE 64/512/2,048/8,192. Since 2026-11-29 MiniLM and the three BGE models run all layers in one fused dispatch at all their lengths, GTE for inputs to 2,048 tokens (tiers 128 to 2,048 fused, then 8,192) and Nomic for inputs to 512 tokens (then 2,048/8,192). |
| Performance | Production-route context sweep for all six from Q8_0 GGUF, with matched four-thread FP32 CPU timings and per-stage costs, is in "Production routes and context sweep" (2026-11-28). Every model beats the CPU at every tested length on its current tiers. The fused encoder is 3 to 7 times faster than the GEMM route for MiniLM, 3 to 12 times for BGE-small, 1.3 to 5 times for BGE-base, 1.5 to 14 times for BGE-large, 1.4 to 11 times for Nomic and 1.6 to 13 times for GTE to 512 tokens (2026-11-29, quiet machine). Remaining: host normalization and conversion on the 8,192 tier of Nomic and GTE and on Nomic's 2,048 tier, attention I/O there. Host: Ryzen AI 9 HX PRO 370, Windows 26200, NPU driver 32.0.20102.3930. |
| Context | MiniLM served its published 256-token limit and BGE served 512-token inputs. GTE matched the publisher at 8,192 tokens. The Nomic Q8_0 GGUF pack passed Phlegm HTTP parity at 2,048 and 8,192 tokens with dynamic RoPE, at all five Matryoshka widths and in both request orders (2026-11-28). Nomic and GTE need a 512-token tier between 64 and 8,192; see the 2026-11-28 results. |
| NPU coverage | QKV projection, attention output projection, and both FFN projections dispatch to the NPU. GTE and Nomic run attention and softmax on the NPU. NPU attention passed end-to-end parity for all four absolute-position encoders, but each layer then switches between two xclbins. It is faster than compact host attention only for BGE-large and BGE-base at batch 4. Tokenization, embedding lookup, normalization, activation, and pooling remain on the host for the GEMM route. On the fused route (MiniLM and the three BGE models, all lengths) only tokenization, the embedding gather (0.05 ms at 256 x 1) and pooling (0.03 ms) are host stages. |
| Speculative decode | Not applicable to an encoder. |
| Published input weights | The registry currently pulls safetensors. The cold tool rebuilt all six Q8_0 candidates directly from GGUF. Serving evidence covers MiniLM at 256 and BGE, GTE and Nomic at 512. The long quantized Phlegm runs and automatic registry installation remain open. |
| Serving and features | Run `oflm-test --embedding` on each tag. GTE sparse output passed live Phlegm parity at 13, 12 and 8,192 tokens (2026-11-28). Nomic Matryoshka widths passed live at 2,048 and 8,192. On the fused tiers (2026-11-29), GTE widths of 128, 256 and 512, GTE sparse output and Nomic widths of 64 to 512 passed through Phlegm HTTP at 64 to 512 tokens. |

| Tag | Published input length to verify | Design family |
|---|---:|---|
| `all-minilm:l6-v2` | 256 in the published Sentence Transformers configuration | `BERT-h384-bfp16` |
| `bge-small:en-v1.5` | 512 | `BERT-h384-bf16` |
| `bge-base:en-v1.5` | 512 | `BERT-h768-bfp16` |
| `bge-large:en-v1.5` | 512 | `BERT-h1024-bfp16` |
| `nomic-embed-text:v1.5` | 8,192 with the publisher's dynamic RoPE scaling | `BERT-h768-gated-bfp16` |
| `gte-multilingual:base` | 8,192 | `BERT-h768-gated-bfp16` |

The Phlegm `5103c86` release build passed a synthetic benchmark with text and
8,192-ID inputs, rejecting token-count mismatches and preserving existing
reports. The six-model hardware matrix is staged with Q8_0 packs, mixed exact
fixtures and batches of one and four. It covers 64 tokens and the lengths in
the table, plus 512 tokens for both long-context models. The live Inkling
session still owns the shared NPU. Hardware results through this entry point
remain open.

Phlegm `718125f` added `--embed-short-design` and optional
`--embed-short-attention` to both serving and benchmarking. Text routing
uses the model tokenizer and task prefix to check capacity. Pretokenized
inputs use their exact lengths. The entire batch takes the short route
only when every input fits. Synthetic HTTP exercised the short boundary,
a mixed-length batch, the 8,192-token ceiling, invalid requests and
short-long-short recovery. A synthetic benchmark recorded both routes.
The queued HTTP run repeats the same 64-token request twice after serving
at maximum context. It records both latencies and requires both results
to equal the earlier short-route vector bit for bit. This measures the
first short request after a route change against an immediate repeat.

The development implementation uses two resident workers because the NPUE
encoder geometry is process-wide. It keeps one shared Phlegm device lock
and dispatches one request at a time. The queued serving check records each
worker's private bytes and working set after startup, with and without the
short route. A Windows dry run using synthetic workers verified the one- and
two-process snapshots. The counters cover the worker processes. The totals
for working sets may count shared pages twice. Measure on hardware and check
the context-switch cost before enabling the route by default. R-0003 and
R-0008 in xdna2-notes document the cost of adding contexts for variants.

The resident worker can report per-request stage timings to Phlegm `06c3e47`.
`phlegm bench embed` records the selected context, projection dispatch count,
total encoder time, and stage times alongside each worker round-trip sample.
The stages cover input preparation, rotary transforms, projections and
synchronization, host and NPU attention, normalization, activation, and
pooling. Stage collection is requested by the benchmark. Older workers may
omit it. The Windows CLI accepted synthetic profiles at contexts 64 and
8,192 and rejected an invalid timing without writing a report. The runtime
patch applied to the pinned OFLM source and reproduced the compiled worker
header. Stage measurements from real Phlegm NPU requests remain open.
Phlegm `f124813` verifies the reported context against the route expected
for each fixture. The pending short-input comparison uses the same two
64-token cases (batch sizes one and four) with and without length routing
for each model, followed by the full context sweep.

The queued Windows run also serves each Q8_0 GGUF with the benchmark's
worker, cache, projection and routing options. It compares single requests
at each tested length and a four-input 64-token batch with the publisher's
FP32 reference. The gate requires exact token counts, ordered unit vectors,
cosine similarity of at least 0.995, and HTTP 400 at the model limit plus one.
MiniLM publisher vectors replayed through a synthetic worker passed this
check through Phlegm HTTP. All six hardware comparisons remain open.

The 512-token comparison also includes MiniLM as an exploratory run. Its encoder has 512 position
embeddings and the publisher uses a 256-token truncation limit for serving. See the
[MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2),
[Nomic model card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5#long-context),
and [GTE model card](https://huggingface.co/Alibaba-NLP/gte-multilingual-base).

## Artifact and input checks

- All five design families from [OFLM pre-v.0.1.0](https://github.com/Atomic-Germ/OpenFlowLM-Next/releases/tag/pre-v.0.1.0)
  passed `check_design_sets.py`. Linux tarball SHA-256
  `58997fb7115bf40903e3edda8184d4ced749a4c622d3c2e53f09f5c0ebf50a13`.
  The release, 512-token and 8,192-token artifacts also passed the instruction-file and slot
  checks. The checker requires every declared stream file, a nonempty xclbin and bootstrap
  instruction image, and the exporter slot assignment for each operation and batch tier.
- The extended comparison uses `--seq 512 --batch 16 --batches 1,4,16`, keeping the largest
  stream at the release design's 8,192 rows. The original batch-multiple-of-four guard rejected
  the one-sequence tier. Its matrix has 512 rows, which meets the exporter's actual 256-row
  tile requirement. The audit still needs to verify the resulting artifact on hardware.
- A standalone build of OFLM's NPUE packer packed all six checkpoints at the lengths needed for
  the extended comparison. The automatic pack path uses 256 positions for BERT and Nomic and
  64 for GTE. The isolated comparison directories carry separately generated containers, with
  512 positions for BERT and 8,192 for the two RoPE models. Container length alone does not
  prove that an encoder computes the publisher's long-context RoPE.
- GTE's live `config.json` changed its model type from `new` to `gte` at
  [publisher commit 6dde5e2](https://huggingface.co/Alibaba-NLP/gte-multilingual-base/commit/6dde5e2ebcac02a5459a3cf310346901fa1dc8ff).
  OFLM's downloader fetched the new file and warned about a hash mismatch. The existing automatic
  packer selects the GTE path by `model_type == "new"`. A subsequent cold-pack probe failed
  with missing `embeddings.word_embeddings.weight` after the config fell through to the BERT
  packer. The config from
  [revision 9bbca17](https://huggingface.co/Alibaba-NLP/gte-multilingual-base/tree/9bbca17d9273fd0d03d5725c7a4b0f6b45142062)
  exactly matches the recorded Git blob hash, `9f640b05ee684e9680fdc90000de85559061c5ef`, and the isolated
  pack succeeded with it.
- The current publisher config encodes the same GTE rotary frequencies as the pinned config.
  For head width 64 the legacy formula uses base `20000 * 8` and divides frequencies by
  `8 ** (2 / 64)`. The current linear formula specifies that base and divisor directly.
  All 32 frequencies agreed exactly in the comparison. Translating the equivalent metadata
  in an isolated directory and running the existing packer produced the same 8,192-position
  NPUE bytes as the pinned checkpoint. Both packs have SHA-256
  `c4b1c592b7164de7e6559abab7e4b7f000a7c8cd0e4e6be04f97e0292d83bbdc`.
  Raw evidence is in `.plans/bert/gte-current.log`.

Use [the comparison utility](../../utilities/bert-embeddings/check.py) with a local checkpoint directory
to make the same exact-length requests to OFLM and the checkpoint's CPU implementation. Use
`--prompt-name document --prefix "search_document: "` for Nomic serving. The utility checks the
server's model identity, processed token count, and vector normalization before recording the
comparison. Long-input performance needs a quiet-machine repeat with the driver and design named.
Use `--mixed --batches 4 16` to compare varied, exact-length fixtures through the same CPU and
serving paths. The utility checks the full batch token count and ordered result indices and
records the lowest cosine in each batch.

## Release design control

Windows OFLM v0.1.0 development binary, performance power mode, release xclbins and independently
packed publisher checkpoints. The control ran during a compiler build, so these records establish
vector quality and serving behavior. The timings are exploratory. For each model, both fixtures
at 32 and 64 tokens passed the server's token-count, model identity and normalization checks.

| Model | CPU cosine range, four requests | `oflm-test --embedding` |
|---|---:|---|
| MiniLM | 0.999593–0.999741 | Pass |
| BGE small | 0.999987–0.999993 | Pass |
| BGE base | 0.999715–0.999806 | Pass |
| BGE large | 0.999750–0.999783 | Pass |
| Nomic | Pending | Eight errors. The suite sends its normal requests without `prompt_name` and the server requires it. Explicit `document` requests passed both lengths. |
| GTE | Pending | Pass with the pinned source config and separately packed container |

Raw reports are under `.plans/bert/release-quality-*.log` and `.plans/bert/release-oflm-test-*.log`
in the bring-up worktree.

The matched control used 64-token varied fixtures, three warmed timed requests per case, and
batch sizes 1, 4 and 16. The CPU reference used FP32 PyTorch with four threads. This table gives
the batch-16 median wall times and the lowest CPU cosine in each batch.

| Model | OFLM HTTP, ms | CPU, ms | CPU / OFLM | Lowest cosine |
|---|---:|---:|---:|---:|
| MiniLM | 52.62 | 134.91 | 2.56 | 0.999559 |
| BGE small | 123.78 | 270.79 | 2.19 | 0.999989 |
| BGE base | 322.81 | 1,014.43 | 3.14 | 0.999789 |
| BGE large | 575.14 | 3,156.25 | 5.49 | 0.999603 |
| Nomic | 399.83 | 1,285.73 | 3.22 | 0.998692 |
| GTE | 387.97 | 1,259.27 | 3.25 | 0.999531 |

All six checks returned the requested 1,024 batch tokens. Dibs ended the run as NOISY and
reported a concurrent Inkling benchmark process. Treat these timings as provisional and repeat
the comparison on a quiet machine before closing the performance gate. Raw measurements are
under `.plans/bert/bench64-quality-*.log`.

## 512-token candidate

All five families compiled and passed the design checker on the same Windows toolchain. Each
family has four streams per tier, at batches 1, 4 and 16. Raw exports are retained under
`.plans/bert/seq512/xclbins`. The SHA-256 values identify the checked designs.

| Family | `design.json` SHA-256 |
|---|---|
| BERT-h384-bfp16 | `e853a0796fdec0d669c24a424e779537da28fa7c2dee8189f1b03f2e4d391a37` |
| BERT-h384-bf16 | `c90e0943ce432a846129b6a52e02461049ecc00fda4d0b0917b5f2cb65fd05aa` |
| BERT-h768-bfp16 | `629f4dd319f20f8e13af048250120ecfc10ec0089d79ea3928decfa9ee857482` |
| BERT-h768-gated-bfp16 | `209efdb401275a80bab9c215668c4e8ead72eebca6a4469562e895688d58f763` |
| BERT-h1024-bfp16 | `61006bcde2e0beb3367482b87fc4abe0f17bc2f4fa6b7b3c0ac5fc9319ee0c95` |

MiniLM's re-export loaded on the NPU with 12 instruction streams and batch tiers 1, 4 and 16.
`oflm-test --embedding` passed. Both 256-token probes agreed with the publisher CPU reference at
cosines 0.999015–0.999122. Both 512-token probes returned a 512-token usage count and agreed at
0.999020–0.999065. The comparison was run during a compiler build, so use it for quality and
coverage. Raw report `.plans/bert/seq512-quality-all-minilm_l6-v2.log`, SHA-256
`2bd1b7d74f209070f95011a4a5b74ce23c19861c164e89292221f0d41fb5257c`.

BGE small served both 512-token requests at CPU cosines 0.999982–0.999984. Its embedding suite
passed. An exact 513-token request received HTTP 500 with a generic server error. The engine
rejected the oversized input, and the REST layer needs to expose that as a client error.

The publisher checkpoint packs for BGE-base, BGE-large, Nomic and GTE also served both
512-token fixtures. Their minimum CPU cosines were 0.999585, 0.999442, 0.997504 and 0.999394,
respectively. In each case the over-limit request returned HTTP 500. Raw checks are in
`.plans/bert/seq512-quality-*.log`.

The single-sequence 8,192-token Nomic/GTE experiment compiled and passed the artifact checker.
It uses four streams and the same 8,192 total rows as the largest release tier. Its
`design.json` SHA-256 is `b73db99879c4bb42d194caf781cd43f7523f3e76fa491ff554e5dbf55f4f67a3`.
Runtime and Nomic dynamic RoPE parity are separate checks.

The [sequence derivation tool](../../npu_offload/gemm_rtp/derive_sequence.py) also generated
an 8,192-token design directly from the 512-token design's batch-16 streams. Its xclbin and
bootstrap instructions are byte-identical to the source 512-token design. Its four per-operation
instruction files are byte-identical to the independently built 8,192-token instructions.
The derived artifact passed the checker. The derived and independently compiled images
also returned the same bytes for one exact 8,192-token GTE request through OFLM.
The vector SHA-256 was
`9e0f8680a72aed87d413871cc9ba2f3e793979ebe10f7504402fabd0a0a8064e`.
A 2,048-token view derived from the same 512-token image also passed the checker. It uses
the 2,048- and 8,192-row streams for batches 1 and 4. The same Nomic fixture is queued
for profiling at 2,048 tokens with both 2,048- and 8,192-row padding.

The 64- and 512-token artifacts have eight shared streams for each family. All 40 corresponding
instruction pairs were byte-identical. The gated family's AIE partition payload, connectivity,
IP layout and memory topology matched using `xclbinutil`. The other four AIE partitions
differed, so this audit does not treat arbitrary release xclbins as interchangeable.

A standalone MiniLM profile using the same 512-token design dispatched four GEMMs per layer
(24 total). Five warm runs measured host attention at 18.1–21.7 ms, softmax at 3.9–5.2 ms,
normalization at 1.5–1.7 ms, conversions and bias at 2.9–4.0 ms, and buffer sync at 0.8–1.5 ms.
GELU ran in the fused host packing path. Kernel dispatch and wait took 9.2–10.7 ms for the first
three runs and rose to 71.5 and 116.6 ms during the last two. Collect a quiet-machine repeat
before using these figures as performance claims.

The full batch-16 comparison demonstrates the cost of padding short requests to the
512-token design. With the same 64-token inputs, the larger design took 4.1–9.6 times
the HTTP wall time of the release design. At the longer input lengths the candidate
was faster than the four-thread FP32 CPU reference. Times are warmed medians in milliseconds.

| Model | 64 tokens, release | 64 tokens, 512 design | Long tokens per input | Long NPU HTTP | Long CPU |
|---|---:|---:|---:|---:|---:|
| MiniLM | 52.6 | 505.0 | 256 | 526.4 | 563.1 |
| BGE small | 123.8 | 1,118.7 | 512 | 1,180.9 | 2,584.0 |
| BGE base | 322.8 | 1,609.6 | 512 | 2,535.6 | 8,403.4 |
| BGE large | 575.1 | 4,630.9 | 512 | 4,838.2 | 28,557.7 |
| Nomic | 399.8 | 1,635.4 | 512 | 1,645.5 | 10,906.9 |
| GTE | 388.0 | 2,031.0 | 512 | 1,988.0 | 11,185.8 |

All requests used the publisher checkpoint packs. Dibs reported concurrent Inkling jobs
during both measurements. The results establish a short-input regression worth addressing.
The quiet-machine production rate gate remains open. Raw results are in
`.plans/bert/bench512-quality-*.log` and `.plans/bert/measure-exact.log`.

## Local encoder stage profile

All 16 cases completed with five warm measurements each on the Windows Strix Point
host documented above. The local driver used 12 host threads divided across two
encoder lanes. Every case was a single input and used the same four NPU GEMM routes
per layer. MiniLM used 24 dispatches, BGE-large 96, and the other models 48.

| Model | Input / capacity | Wall ms | NPU GEMM wait ms | NPU sync ms | Host QK and AV ms | Host softmax ms | Host norm ms | Conversion and bias ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniLM | 256 / 512 | 31.56 | 6.83 | 0.62 | 16.58 | 3.47 | 1.07 | 2.50 |
| BGE small | 512 / 512 | 167.65 | 114.64 | 1.79 | 34.85 | 7.50 | 2.31 | 4.94 |
| BGE base | 512 / 512 | 220.29 | 142.86 | 2.44 | 53.40 | 8.18 | 3.78 | 8.59 |
| BGE large | 512 / 512 | 761.36 | 466.87 | 6.37 | 202.37 | 25.25 | 10.28 | 24.62 |
| Nomic | 2048 / 2048 | 2002.67 | 329.68 | 11.71 | 1422.83 | 162.73 | 14.96 | 44.53 |
| Nomic | 2048 / 8192 | 61591.80 | 553.43 | 21.81 | 58407.00 | 2361.66 | 65.11 | 157.57 |
| Nomic | 8192 / 8192 | 61854.60 | 560.24 | 22.33 | 58659.10 | 2398.53 | 63.80 | 154.19 |
| GTE | 512 / 512 | 305.66 | 193.66 | 2.99 | 56.08 | 9.84 | 4.32 | 31.72 |
| GTE | 8192 / 8192 | 59871.10 | 589.37 | 21.26 | 56155.10 | 2453.07 | 64.10 | 515.47 |

Columns report separate medians. The fused activation runs in the conversion path.
The short cases showed large variation in device wait. For example, MiniLM at 64
tokens ranged from 7.09 to 124.02 ms wall time, and its device wait ranged from 3.61
to 117.80 ms. At 8,192 tokens, Nomic and GTE spent over 90% of the median call in
the host QK and AV passes. Moving those operations remains the priority for long input.

Raw report `.plans/bert/profile-matrix.log`, SHA-256
`2a683c0d4cf24737e37fee381f45ae6d11aebabef62534d91f3f30bc5a5f8ab4`.

## MiniLM cold GGUF at 256 tokens

OFLM packed the public Second State Q8_0 GGUF on first use in an isolated model
directory and loaded the 256-token view of the release GEMM image. It loaded 16
streams over batch tiers 1, 4, 8 and 32. Single and batch-4/16 requests at 64, 128
and 256 tokens matched the publisher CPU model. The minimum cosine at 256 was
0.999477. The batch of 16 took 195.2 ms through OFLM and 568.9 ms on the CPU
reference in this run. The ordinary embedding suite passed its nine applicable
checks. The exact 257-token request produced HTTP 500 and failed the separate
over-limit gate.

Raw report `.plans/bert/minilm256-quality-all-minilm_l6-v2.log`, SHA-256
`3d64db2c1488c83950d45ae6ab5694935454eda5e2c9df348d07663558c9cc63`.

## Long-context Nomic and bidirectional attention

The 8,192-token design served exact Nomic inputs through `oflm serve` with the staged
publisher weights. Both 2,048-token fixtures scored at least 0.997861 against the
publisher's CPU model. The two exact 8,192-token fixtures scored 0.456015 and 0.455719.
The observed HTTP timings were 47.9?74.9 s at 2,048 tokens and 74.4?94.7 s at 8,192,
with the 8,192-token design padding both lengths to the same capacity. The exact
8,193-token request returned HTTP 500. Raw results are in
`.plans/bert/seq8192-quality-nomic-embed-text_v1.5.log`, SHA-256
`5848771e0d0b2432d201df3dc3d744133dcbe8156e3a90a942b4051bd06f3613`.

The same hardware uses the pack's static theta. The publisher's dynamic RoPE uses the
original theta at or below 2,048 tokens and scales it as the sequence grows. A
diagnostic pack changed only theta to 7453.483032, the value for an exact 8,192-token
request. It reduced cosine at 2,048 tokens to 0.939621 and 0.940555, compared with
0.997938 and 0.997862 on the original pack. On the first full-length fixture it
restored cosine from 0.456015 to 0.997399. The second changed from 0.455719 to
0.997418. All 150 packed tensor payloads were unchanged. The rotary base must be
selected by each input's true length, across both request order and batches. For
length L above 2048, the publisher's dynamic NTK base in this model is
1000 ? (2L/2048 ? 1)^(64/62). At or below 2048 it is 1000.
Raw report `.plans/bert/rope-fixed-seq8192-quality-nomic-embed-text_v1.5.log`,
SHA-256 `c7ae0cb66d7f9b44e7838660c31f8f096b56fd8093987e2449570c19df79dda3`.

The in-progress host profile already has a paired Nomic measurement with the same
2,048-token input. In five warm runs per route the 2,048-capacity view took
1.95?2.05 s and the 8,192-capacity view took 53.28?67.20 s. The host QK and AV
passes grew from 1.40?1.47 s to 50.06?63.78 s, while host softmax grew from
0.16?0.18 s to 2.33?2.52 s. The profile measures a local encoder call. Five warm
calls with an exact 8,192-token Nomic input took 61.00?63.71 s. Host QK and AV
accounted for 57.68?60.46 s and softmax for 2.36?2.46 s. Five corresponding GTE
calls took 58.28?61.68 s, with 54.58?58.04 s in QK and AV.

A local integration build is queued on the two long-context families. It routes
post-projection Q/K/V through the NPU attention image, selects the mask from the
actual input length, and chooses Nomic's rotary table per input. The existing NPUE
weight layout folds the attention scale into Q. Detiling the first projection of
each actual NPUE pack produced exact BF16 matches against the publisher tensors
with Q multiplied by 1/8 and K and V unchanged. The GTE QKV bias matched the same
scaling rule, and the Nomic bias was all zeros. The probe reverses that power-of-two
scale during BF16 packing before using the checked attention image.
The local probe built successfully with MSVC. It reuses the static rotary table
through 2,048 tokens and builds the dynamic table once per unique longer length
in the request. It checks a
2,048 ? 8,192 ? 2,048 sequence within one instance. The same-binary GTE comparison at 8,192 tokens measured 74.58 s with host
attention and 1.77 s with NPU attention. The two vectors had cosine 0.999731.
Dibs reported background compilation and another benchmark at the end of the
paired run, so these are observed times. Raw report
`.plans/bert/integrated-npue-match.log`, SHA-256
`7afcf43580d67d5ccf8525aead14d92a2ae2fc5b969a85e157c99a0fc0d2fffd`.

| Model | Input / capacity | Local wall ms | NPU attention ms | Attention packing and sync ms | Publisher CPU cosine |
|---|---:|---:|---:|---:|---:|
| GTE | 512 / 512 | 363.34 | 72.56 | 3.92 | 0.999194 |
| GTE | 8192 / 8192 | 1703.32 | 673.61 | 121.95 | 0.999424 |
| Nomic | 2048 / 8192 | 1415.95 | 672.80 | 31.81 | 0.997835 |
| Nomic | 8192 / 8192 | 1580.31 | 676.46 | 126.37 | 0.997498 |

All four local integration cases passed parity. Nomic's two 2,048-token outputs
were byte-identical across the 2,048 ? 8,192 ? 2,048 sequence. The prototype used
one lane and 12 host threads. It is a standalone NPUE run. The normal serving
route still uses host attention and requires its own integration and validation.
The [tracked attention adapter](../../npu_offload/gemm_rtp/bert_attention.hpp) and
[per-input rotary base](../../npu_offload/gemm_rtp/nomic_rope.hpp) reproduced all
four validated local outputs byte for byte. The adapter reads the exported device
image and instruction stream after artifact verification, consumes the existing
NPUE-scaled QKV layout, and returns token-major FP32. Raw replay
`.plans/bert/tracked-npue-run.log`, SHA-256
`604a8d1f6d2ef11a3c3438a35936aa5d04a127af31c0b337f8d91a434f2c3a0c`.

The [NPUE probe build](../../utilities/bert-embeddings/build_npue_probe.py) builds
the probe, the resident worker (`--worker`) and the packer (`--packer`) from this
repo's `src/open_npue`, in an x64 MSVC developer shell. That directory was imported
unchanged from OFLM commit `9b1409d3e150e3602936307f5ff725c7bb4ac8af`; the BERT
encoder changes, formerly a patch, are commits on top of it (2026-11-28). The
in-tree worker returned the same bytes as the patched build on Nomic requests at
64, 512 and 2,048 tokens and a reduced-width batch. Use `--xrt-include` for the XRT
core include directory, `--xrt-lib` for the coreutil import library,
`--boost-include` for the Boost headers, and `--output` for the executable. Put the
matching XRT runtime libraries on `PATH` for execution.

Set `NPUE_BERT_ATTENTION_PROBE` to an exported attention directory. Set
`NPUE_NOMIC_DYNAMIC_ROPE=1` for Nomic v1.5. Run the executable with `PACK DESIGN
FIXTURE PREFIX OUTPUT` and append `FIXTURE OUTPUT` pairs to reuse the resident
encoder. The build replay matched all four recorded vectors byte for byte and
again produced identical Nomic outputs before and after the 8,192-token request.

Pass `--worker` to the same build command to build the resident NPUE text
worker. Run it with `PACK DESIGN [ATTENTION-DIRECTORY]`. The worker
loads one model, enables Nomic v1.5's per-input rotary scaling, reports its
capacity and prompt names in a protocol-1 greeting, and accepts newline-delimited
JSON requests with `texts` or `token_ids`. Text callers may use `prompt_name`.
Token-ID callers supply unpadded sequences including any task prefix and special
tokens. Its stdout carries only protocol records. Device diagnostics go to stderr.

The worker and probe verify the attention manifest geometry, both payload sizes
and both SHA-256 digests at startup. They check that the attention and projection
designs have the same sequence length, then give XRT the checked bytes from
memory. The native loader accepted the 512-, 2,048- and 8,192-capacity exports
and XRT read the same xclbin UUIDs from memory and disk. The worker refused
a bit change in either payload, a shortened instruction stream, a changed
runtime marker and a missing manifest before opening the model. Raw report
`.plans/bert/native-attention-loader.log`, SHA-256
`7f196a767250d44d143facb3025870d84b3ff2d43e2779f829c0d3d6a6f6e1ea`.

On the Strix Point NPU, the built worker returned byte-identical vectors for
GTE at 8,192 tokens and Nomic at 2,048 and 8,192 tokens. It preserved the Nomic
batch-of-two order and output bytes. Requests above capacity returned the actual
token count and the 8,192-token limit as an invalid request. A valid Nomic
request after that error produced the original short vector. Raw log
`.plans/bert/npue-worker-smoke.log`, SHA-256
`0b1ffe1006e62a3ed71a1e06d8586a82b5cfd35da8980b4b27e032957919e043`.

Pretokenized inputs use the same tier selection, masks, embeddings and
pooling as text. The offline native check loaded the extended Nomic and GTE
Q8_0 packs. For both encoders it reproduced every token, mask and padding
entry from their 8,192-token text fixtures. It rejected the 8,193rd input
token, empty sequences and IDs outside each vocabulary. Raw report
`.plans/bert/token-ids-prep.log`, SHA-256
`bcc455644c0e580a02d81ab0603f2ee75d3d77efc3a5d811ec855d78ea082426`.
The Phlegm HTTP test with a synthetic worker exercised 8,192 flat IDs, an
ordered mixed-length batch and HTTP 400 at 8,193 IDs. Live vector equivalence
through Phlegm remains to be verified on the NPU.

Raw run `.plans/bert/integrated-npue-run.log`, SHA-256
`446873b6e77e41690d294def3268e3bd83a78b19107bdb914349f0d604880fa1`.
CPU comparison `.plans/bert/integrated-npue-verify.log`, SHA-256
`99544812427dfd9a8634b20a035ede02a4b9f66602c006925159ddf218008a09`.
The [BERT attention exporter](../../open_kernels/export_bert_attention.py) now records
capacity, head geometry, BF16 layout, scale, runtime length marker, and both payload
hashes. The hardware checker uses that contract, and the integration probe checks
it before starting the encoder. Offline validation accepted the two known images
and rejected both a different requested capacity and a bit-changed instruction stream.
An independent 512-token build through the exporter passed manifest validation
and reproduced the earlier instruction bytes. Its NPU smoke is queued.

The existing bidirectional [FlashAttention design](../../open_kernels/designs/whisper_fa/README.md)
compiled at 512 and 8,192 tokens with 12 heads and head width 64, the gated encoder
geometry. The new [hardware check](../../utilities/bert-embeddings/check_attention.py)
compares BF16 I/O with a float64 CPU oracle at query-tile boundaries and verifies that
the first query attends to the last valid key. The Strix Point NPU passed the
static 512- and 8,192-token checks, including the 8,192-capacity build with 2,051 valid
keys. Outputs were finite and bit-identical across two dispatches per case.

| Attention capacity | Valid keys | Minimum sampled row cosine | First / second dispatch (ms) |
|---:|---:|---:|---:|
| 512 | 512 | 0.999495 | 3.81 / 1.11 |
| 8192 | 8192 | 0.999584 | 88.51 / 70.35 |
| 8192 | 2051 | 0.999336 | 87.12 / 72.96 |

The harness measured submit and wait for a single layer with synthetic BF16 inputs.
Raw report `.plans/bert/attention-run.log`, SHA-256
`83ab92d7335e42e8698c51e62880f30965777d5e30048e5c7b4eec0b2b0b1dbf`.

The 2,051-valid-key build completed. An isolated runtime-parameter prototype also
compiled at 512-token capacity. It writes a length register and releases a barrier on
each of the 32 compute tiles before those tiles run the existing key-mask arithmetic.
The transaction verifier found 32 distinct length writes and changed the mask from
381 to 259 valid keys without changing the xclbin (SHA-256
`25d9aaf2737ff0c4346c6042c2853f88d052563382a6ed6e74efe4e77b7eb246`).
This verifies how the length is conveyed in the stream. The NPU parity check must
still establish that the new value reaches each worker on repeated dispatches.
The 8,192-capacity prototype also compiled. The same verifier patched all 32 tile
writes to set 2,051 valid keys without changing its xclbin. The optional
`FA_RUNTIME_VALID_LEN` path is now in the shared design. At 512 capacity the tracked
runtime build matched the prototype's instruction stream and XRT connectivity. The
tracked static build matched its pre-change instruction stream and connectivity.
The compiled PDI bytes differ between builds. The tracked 512-capacity runtime
image passed at key lengths 259, 381 and 512 with bit-identical repeats and a minimum
sampled row cosine of 0.999449 over all three lengths. Warm dispatch times ranged from
1.13 to 1.28 ms. The 2,048-capacity runtime passed at 1,027 and 2,048 valid keys.
Warm dispatches took 14.39 and 12.97 ms in those two cases. At capacity 8,192,
the runtime passed at 2,051 and 8,192 valid keys with warm dispatches of 56.18 and
58.71 ms. Alternating valid lengths in one resident context reproduced the
isolated outputs byte for byte at capacities 512 and 8,192. The harness patches
and syncs the same instruction buffer and caches all 32 register offsets. After
the first lookup, the observed full-capacity patches took 0.009?0.011 ms. The checker also
accepts captured Q/K/V in float32, comparing the device output against float64
attention over BF16-rounded inputs and reporting the extra error due to rounding the
original tensors. Layers 0 and 11 were captured at 512 and 8,192 tokens. In the independent CPU
calculation, BF16 input rounding alone gave a minimum sampled row cosine of
0.9998407 and worst head-relative L2 of 0.006247 across the four captures.
Raw report `.plans/bert/gte-real-qkv-rounding.jsonl`. NPU replay of all four captures passed. The lowest sampled row cosine against the
BF16-rounded float64 oracle was 0.997377, and the largest head-relative L2 was
0.028853.

GTE served both 2,048-token fixtures on the 8,192-capacity encoder and matched
the publisher CPU vectors with a minimum cosine of 0.999475. The observed single
request timings were 83.2?86.0 s. The two exact 8,192-token requests scored 0.999570
and 0.999543, taking 93.6 and 81.8 s through HTTP compared with 26.1 and 28.0 s for the
CPU references. The exact 8,193-token request returned HTTP 500. Raw results are in
`.plans/bert/seq8192-quality-gte-multilingual_base.log`, SHA-256
`7698157fba16eb420f7e7dd3a82e41c11fdf7f604ea6c93e9ccb5fe5a6325daf`.

## Published GGUF candidates

Five pinned Q4_K_M downloads matched their Hub SHA-256. The loader's compatibility depends on the
tensor types inside each file. The tag alone does not establish that coverage.

| Model | Candidate source | Input check |
|---|---|---|
| MiniLM | Jarbas, `cd9d5518` | Contains Q5_0 tensors. OFLM add refuses this file. |
| BGE small | CompendiumLabs, `d32f8c04` | Contains Q5_0 tensors. |
| BGE base | CompendiumLabs, `24914efd` | F32, Q4_K and Q6_K. Runtime and quantized quality still to check. |
| BGE large | CompendiumLabs, `03b9bf10` | F32, Q4_K and Q6_K. Runtime and quantized quality still to check. |
| Nomic | Nomic AI, `0188c9bf` | Q4_K_M includes Q5_K. |
| GTE | No matching published GGUF found in the initial Hub search | The current NPUE GGUF adapter accepts `bert` and `nomic-bert`. GTE needs its own conversion and loader validation. |

A follow-up Hub search found a related [GPUStack reranker GGUF](https://huggingface.co/gpustack/gte-multilingual-reranker-base-GGUF)
with `general.architecture=new` and the same fused projection tensor names. It is a
separate checkpoint with different weights and rotary metadata. The isolated quantization
experiment uses the original embedding checkpoint, whose tokenizer has 250,002 real
pieces and whose embedding table has 250,048 rows. The spare 46 rows are marked unused
in the GGUF vocabulary, and the exact publisher tokenizer is retained. The
prototype emitted 138 tensors into a 348,620,160-byte Q8_0 GGUF and verified their
names, source shapes and finite dequantized values on readback. SHA-256 is
`c12175db0b1b7f2dc6daacc2e72dc0203b89921433e8d4f6cc5273c76bedc574`. The readback tensors were replayed through the
existing GTE packer to stage an NPU quality check. On CPU, embeddings made from the
dequantized tensors matched the original publisher weights at 64, 512 and 8,192 tokens
with cosines 0.999816, 0.999789 and 0.999789. These are single dense CLS fixtures.
Raw report `.plans/bert/gte-gguf-cpu.log`, SHA-256
`3eca5adcc2ff1c9e2480ec10d906316a4e74f55f7b60d9e4a561a4901728bcdd`. The reproducible
[converter](../../utilities/bert-embeddings/convert_gte_gguf.py) accepted the current
publisher directory and emitted a byte-identical GGUF. It takes the checkpoint directory
and a new output path and requires the Python `gguf`, `numpy` and `safetensors` packages.

The replayed NPUE pack served 64- and 512-token single and batch-4 requests with a
minimum cosine of 0.999379 against the original publisher CPU model. It passed
`oflm-test --embedding`. Both exact 8,192-token fixtures scored at least
0.999449 against the publisher, with 79.6 and 84.0 s through HTTP. The
serving checker can enforce a named minimum cosine across all configured single
and batch fixtures in addition to the token-count and input-limit checks. The new
[GGUF staging utility](../../utilities/bert-embeddings/stage_gte_gguf.py) reconstructs
the tokenizer, tensors and equivalent legacy RoPE config using the GGUF as its only
input. This leaves native NPUE packing and tokenizer generation to the existing
packer. Staging from GGUF alone produced the same dequantized weights as the
validated replay, SHA-256
`f122116c8429466db7d262be8466a366c34e7964ed3b02bd52e462587e81392e`.
The tokenizer JSON also matched the publisher bytes. The isolated model directory
initially contained only the reconstructed config, weights and tokenizer. The
default registry compared the staging files with its entry for the original
safetensors, redownloaded that checkpoint and its modern config, and then fell
back to the wrong packer. With a local registry and the new provenance record,
OFLM cold-packed all 150 tensors and generated the tokenizer table. Its automatic
pack capped the position table at 64 rows, so startup refused the 512-token
design. The extension utility verified the baked rotary frequencies against
the GGUF and expanded the unused position table. The resulting 8,192-token NPUE
was byte-identical to the separately built and served reference, SHA-256
`ac9b5460d9a1bf4b278f03cebcd12282594cd747e60a6991b93d43950a30c9a7`.
Stock `oflm serve` loaded this exact extended pack with the 512-token design and
the local registry. Two single requests and one batch of four at each of 64 and
512 tokens passed the CPU comparison, with minimum cosine 0.999379 against the
0.995 gate. `oflm-test --embedding` passed all nine applicable checks. The suite
skipped its bundled reference and task prompt checks for this model. The separate
CPU comparison supplies the numerical reference. Raw logs under `.plans/bert/`
are `gte-gguf-local-extended-quality-gte-multilingual_base.log` (SHA-256
`bcab236ad34a0e5bc587a8fcc7750bb612389aea3a01adb2b295c27421d59d58`) and
`gte-gguf-local-extended-oflm-test-gte-multilingual_base.log` (SHA-256
`ffbe16050dd30e677e6a5f537647231fceeb1a2a7078da28c02db884d1472203`).
Native registry, automatic full-length packing and GGUF dispatch remain OFLM work.

OFLM add installed Q8_0 for MiniLM from Second State, BGE small/base/large from CompendiumLabs,
and Nomic from the original publisher. Each file was checked as GGUF file type 7. The five
models loaded from GGUF and passed the batch-4 bit-identity gate on the 64-token release design.
Nomic needed `--prompt-name document`. These runs used an isolated registry overlay with the
canonical tags because the installed backend rejects custom embedding tags even after the
installer registers them. The generated entries label Q8_0 weights as bf16. The local
overlay records Q8_0 and leaves the user registry alone. The 32- and 64-token HTTP probes also
matched the original CPU checkpoints. The sample is two fixtures per length.

| Q8_0 model | Minimum CPU cosine | `oflm-test --embedding` |
|---|---:|---|
| MiniLM | 0.999314 | Pass |
| BGE small | 0.999867 | Pass |
| BGE base | 0.999574 | Pass |
| BGE large | 0.999696 | Pass |
| Nomic | 0.997948 | The explicit document requests passed. The embedded suite still omitted the required task prompt. |

These release-design runs cover 32 and 64 tokens. Raw reports are
`.plans/bert/gguf-quality-*.log`, `.plans/bert/smoke-gguf-canonical.log` and
`.plans/bert/nomic-gguf-document.log`. The compatible Q4 comparison uses MiniLM Q4_0 from
Second State, BGE small Q4_0 from ChristianAzinn, BGE base and large Q4_K_M from CompendiumLabs,
and Nomic Q4_0 from the original publisher.

| Q4 model | Lowest CPU cosine across single requests and batch-4 fixtures |
|---|---:|
| MiniLM Q4_0 | 0.953409 |
| BGE small Q4_0 | 0.973202 |
| BGE base Q4_K_M | 0.985465 |
| BGE large Q4_K_M | 0.985452 |
| Nomic Q4_0 | 0.861227 |

The Q4 trials ran at 32 and 64 tokens. They used varied context at 64 tokens and the same short
fixtures at 32 tokens. All loaded on the NPU. The Q4 results favor Q8_0 for the provisional
selection. Both formats unpack to the same NPU weight layout, so the primary benefit of Q4
here is the smaller download. Raw reports are under `.plans/bert/q4-quality-*.log`.

For the extended Q8_0 trials, the [position-table utility](../../utilities/bert-embeddings/extend_npue.py)
restores the missing rows from the original verified GGUF. Nomic uses the existing zero-table
convention for RoPE within its GGUF's declared context. All five staged 512-token containers
matched the original automatic packs byte for byte outside the position tensor.

The staged Q8_0 packs for MiniLM and all three BGE models served 512 tokens per input, including
batch 4 at 2,048 total tokens. Their lowest cosine across the two single inputs and the batch
was 0.999443 for MiniLM, 0.999891 for BGE-small, 0.999720 for BGE-base and 0.999717 for BGE-large.
MiniLM's 512-token run is exploratory beyond its published 256-token serving limit. Raw outputs
are under `.plans/bert/q8-long-quality-*.log`. This verifies the staged weights and kernels
while the automatic release pack still needs to preserve those position rows.

The CPU replay also compared these four Q8_0 GGUFs with their publisher
checkpoints at the serving limits. Each comparison used two mixed inputs.
Every tokenizer ID matched the rebuilt WordPiece vocabulary. The comparison
pools the final hidden states, so the original classifier pooler is unused.

| Model | Input tokens | Minimum cosine |
|---|---:|---:|
| MiniLM | 256 | 0.999767 |
| BGE small | 512 | 0.999891 |
| BGE base | 512 | 0.999900 |
| BGE large | 512 | 0.999910 |

Raw report `.plans/bert/bert-absolute-q8-cpu-limit-parity.json`, SHA-256
`071b2f20cfbb63c67ada7416b20dae9a196dc766df465e43c54d38a681a752ca`.

The staged Nomic Q8_0 pack also served exact 512-token singles and batch 4 with
`search_document`. The minimum CPU cosine was 0.997649. The unmodified OFLM test suite
still failed its generic requests without the required prompt. This run covers 512 tokens
with the standard rotary settings. It leaves the 8,192-token dynamic RoPE gate open.

Nomic's published GGUF declares 2,048 tokens as its default and documents an
8,192-token extended context. The `--nomic-dynamic-rope` option in
`extend_npue.py` exposes that capacity for packs with matching Nomic v1.5
identity and rotary geometry. The ordinary packing ceiling stays 2,048.
[Publisher GGUF card](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF)

The published Q8_0 GGUF with SHA-256
`3e24342164b3d94991ba9692fdc0dd08e3fd7362e0aacc396a9a5c54a544c3b7`
produced an 8,192-position NPUE pack with SHA-256
`121598c1e75bc06030dd572a5d2a585669abcfb305d289cde94163e5076047f9`.
The 149 non-position tensors were byte-identical to the 512-token GGUF pack.
The utility rejected 8,192 without the option and 8,193 with it.
Runtime parity for the extended quantized pack remains open.

## Attention candidates for MiniLM and BGE

The runtime-length design now compiles 12 heads of width 32 for MiniLM at
256 tokens and BGE-small at 512 tokens, and 16 heads of width 64 for BGE-large
at 512 tokens. The binary loader verifies these manifest geometries and
requires them to agree with the selected encoder. The worker and profiler
both build with the new shapes. The original 12-by-64 format remains readable.
Its 512-token control rebuild reproduced the recorded instruction bytes.

The instruction checker found one runtime length update on each of the
32 compute tiles for all three new images. A separate 512-token rebuild
reproduced the instruction stream for each geometry. The linked core
programs and allocated local-memory window fit the R-0001 budgets.

| Geometry and capacity | Largest program | Stack reservation | Largest reserved local extent plus static data |
|---|---:|---:|---:|
| 12 × 32 at 512 | 13,904 B | 2,048 B | 31,620 B |
| 16 × 64 at 512 | 14,992 B | 2,048 B | 62,340 B |

An offline check of each first-layer GGUF-derived QKV pack found the expected
`1/sqrt(head_width)` fold on Q weights and biases. K and V matched their
unscaled sources. The adapter reverses the Q fold before the FlashAttention
image applies its native scale. CPU reference captures at the first and last
layers of all three encoders are staged for device comparison.

The queued run checks each candidate independently. A candidate enters the
serving and benchmark trials only after its synthetic mask tests and both
layer captures pass on the device with the same artifact manifest. The run
then pairs host and NPU attention on identical full-context fixtures at
batch sizes one and four. Synthetic runner checks verified that a failing
candidate and a mismatched manifest hash both keep host attention selected.

The hardware accuracy, dispatch and HTTP gates remain open. Raw instruction
and ELF report `.plans/bert/attention-shape-offline.log`, SHA-256
`bf1ced9c0716cf7da08a6f1e92c8139bffba57f697920db5a8077fd7922710de`.
Packed operand check `.plans/bert/attention-shape-qkv.log`, SHA-256
`e4483d1d655843795702cc042153ffe21660bd7140cc1647a16b555ab3d271b4`.

The first device run failed every 12-by-32 dispatch with XRT state 8.
That export used a 64-row Q tile and a 32-row K tile in one FIFO. The
replacement gives both tiles 32 rows and checks that invariant at build
time. Both corrected capacities built twice with identical instruction
streams and passed the 32-tile length-patch check. The largest program
was 13,136 bytes and the largest reserved local extent plus static data
was 17,860 bytes. The existing 12-by-64 control reproduced its instruction
stream unchanged. Device parity for the corrected geometry remains open.
The 16-by-64 BGE-large image passed
both captured layers and the 257-key mask test. Its 512-key synthetic
worst-head relative L2 was 0.038506 against a 0.03 limit, so it stayed on
host attention. The remaining 16-by-64 gate needs a precision investigation.

On the failing fixture, fitting a separate scalar gain to every output row
still left 0.032915 relative L2 on the worst head. A CPU model of BF16
rounding and the four-stage merge with exact exponentiation and matrix
products estimated 0.006103 L2. A separate EBS8 rounding control on Q, K and
V gave 0.018909. These CPU approximations motivate isolating the matrix
path on the device. Raw report
`.plans/bert/bge-large-attention-error-decomposition.json`, SHA-256
`fee5a8cf0d54627c251cc3125e291bac8a30ed851f00697baf51fc5a612c0fef`.
The BERT exporter can build this geometry with `--native-bf16`. This
candidate keeps the same memory layout and runtime length mask. Its largest
core program is 15,760 bytes. Static disassembly found a 2,112-byte frame
and at most 3,840 bytes in positive stack adjustments summed over a core,
so the native build reserves 4,096 bytes. The largest reserved local
extent plus static data is 64,388 bytes. The BFP16 control reproduced its
instruction stream. Device parity and latency remain open. Raw budget
report `.plans/bert/bge-large-native-bf16-budget.json`, SHA-256
`f55e9f3b41e7a5986bccf75d72925b8af79e9a60bdd88add6e2989d4fd0db527`.

## First live Phlegm performance run

On Ryzen AI 9 HX PRO 370 with Windows 26200, NPU driver 32.0.20102.3930
and the Windows Balanced power scheme, MiniLM served directly from its
Q8_0 GGUF. Minimum HTTP cosine was 0.999391 and a 257-token request
returned HTTP 400. Each benchmark median used three warm samples.

| Tokens per input | Batch | Routed latency, ms | Input tokens/s |
|---|---:|---:|---:|
| 64 | 1 | 11.95 | 5,358 |
| 64 | 4 | 12.74 | 20,092 |
| 256 | 1 | 18.87 | 13,563 |
| 256 | 4 | 40.32 | 25,397 |

On the paired 64-token controls, routing reduced latency from 13.83 to
11.98 ms for batch one and from 37.17 to 12.42 ms for batch four. Private
worker memory at startup grew from 146.6 MB to 293.1 MB. At the 256-token
limit, batch four spent 15.43 ms in host attention and softmax combined,
11.32 ms in projection dispatch and wait, and 4.83 ms in conversion and
bias. The host attention path remains a target for this workload.

GTE and Nomic also passed the resident FP-pack HTTP parity at 8,192 tokens.
The remaining five GGUF benchmarks hit shared NPU lock contention during
server startup. The timings above are development measurements and need
a repeat under controlled load before release. Raw log
`.plans/bert/hardware-gates.log`, SHA-256
`dc3df8689291a2f8c740e49c84a4789e37fc17c422bcef7470196f2c88b25073`.
MiniLM matrix SHA-256 `109c331e3d502071f707030c1630f6e61e80a3eb34c3e41b5f23c4ffdeef7866`.

The BGE-small retry passed its routed Q8_0 HTTP checks. Minimum cosine
against the publisher was 0.999866 across the three cases. The 512-token
single request took 96.04 ms, the 513-token request returned HTTP 400, and
both repeats of the short request after the full-route call matched the
earlier vector. The remaining timing controls waited on a competing Phlegm
job. HTTP records `.plans/bert/bge-small-gguf-http.jsonl`, SHA-256
`aed769d10551e04474c48bf13ea30cb7a73a2ff6d6294b47cc68f9aa1d1e12fc`.

### Skipping padded host queries

The resident embedding service supplies each lane's occupied row count to
the host attention path. QK, softmax and AV only produce occupied query
rows. The first revision retained the padded key span to isolate query
pruning. The projection shapes remain fixed, with zero attention output
for unused rows.

Extracting the original and revised host loops into a single-thread AVX2
test gave identical occupied output bytes for MiniLM's captured QKV and
synthetic 32- and 64-wide heads. The cases included mixed lengths, an
unused batch lane, and a fully occupied 512-token request. At four
64-token inputs in the fixed 256-token design, the isolated attention
median fell from 13.35 to 3.23 ms. At full capacity the two medians were
20.09 and 20.24 ms. The native worker built successfully. The service-level
parity check and baseline–candidate–baseline benchmark remain queued.
CPU loop log `.plans/bert/npue-query-pruning-cpu.log`, SHA-256
`3a00effd5db636c8c2f9b959ec85e6a9c125fb0ed4c2ebdab4e2699b0f63bac5`.

The follow-up removes fully padded eight-key groups and retains the mask
on the final partial group. Its occupied rows matched the query-only
reference byte for byte on seven AVX2 replays, including captured MiniLM
and BGE-large QKV, mixed lengths, empty lanes, and the 511/512 boundary.
For four 64-token inputs with a 256-token design, the isolated median
fell from 3.57 to 0.67 ms in the paired CPU loop test. The live comparison
now includes both revisions and the two-worker route. CPU loop log
`.plans/bert/npue-key-pruning-cpu.log`, SHA-256
`538f734fc2c252f70329087e87161c771fae0964fc33f3c2db3eda13fc38e8bc`.

The MiniLM comparison profiles the revised worker with one resident
process and with the 64-token route enabled. The original single-worker
run brackets both trials. This checks whether the short route still earns
its extra resident memory after removing padded query work.

The compact host layout stores each head's occupied queries by its
rounded key span. Full-length requests and device softmax retain fixed
strides. A fresh score buffer for four 64-token MiniLM inputs on the
256-token design needs 0.75 MiB instead of 12 MiB. The buffer-size
check for one 64-token input on an 8,192-token host design was 192 KiB
instead of 3 GiB. Resident buffers can retain capacity after a longer
request. The AVX2 replays, including short–full–short reuse, matched
every occupied output byte. The matched MiniLM run includes this variant.
Raw log `.plans/bert/npue-compact-scores-cpu.log`, SHA-256
`07b9db36d33cef5a823a74e8539fb3cdea486f14c0ede9ca8a4bbb273db6ee41`.

### Intermediate context for Nomic and GTE

The current 64/8,192 route sends a 512-token input to the 8,192-token
projection design. The queued comparison keeps the same full route and
tests a 512-token secondary design with host or NPU attention. All four
trials per model use identical Q8_0 packs and 64- and 512-token fixtures
at batches one and four. Runs with the existing 64-token secondary
design bracket the two alternatives. Preflight verified that all three
capacities use the same weight layout. Device timings are pending.

Both comparisons retain the original samples and record the median of the
per-round speedups against the geometric mean of the bracketing samples.
The report checker verifies the fixture, full design, model hashes and
machine settings, as well as the selected context for every sample.
A control-median drift above 5% calls for a repeat before using the ratio.
The paired runners acquire the shared NPU lock before the first control
and hold it through the final control. Their Phlegm children serialize on
a lock scoped to the acquired lease. A Windows synthetic test verified
that acquisition waited for an external holder and that the shared lock
was released after both a passing and a failing trial.

## 2026-11-28 hardware results

Strix Point, Ryzen AI 9 HX PRO 370, Windows 26200, NPU driver 32.0.20102.3930,
Balanced power scheme. NPU runs held the Arbiter `npu` lease; benchmarks held
`--measure`. All models served their Q8_0 GGUF through the Phlegm GGUF cache with
the compact-score worker (SHA-256 prefix `d5c86de9`).

### Length tiers for Nomic and GTE (2026-11-23 run, recorded now)

The bracketed comparison replaced the 64-token short route with a 512-token design.
For 512-token inputs the 512 design was 10–17 times faster than the 8,192 design.
For 64-token inputs it was 2–5 times slower than the 64-token design. Medians in ms;
the 8,192-design figure is the geometric mean of the bracketing controls.

| Model | Case | 8,192 design | 512 design, host attention | 512 design, NPU attention |
|---|---|---:|---:|---:|
| Nomic | 512 × 1 | 1,327 | 117.6 | 123.5 |
| Nomic | 512 × 4 | 5,274 | 418.3 | 304.2 |
| GTE | 512 × 1 | 1,689 | 134.8 | 163.4 |
| GTE | 512 × 4 | 6,932 | 484.9 | 422.3 |

Both long-context encoders therefore need three tiers: 64, 512 and 8,192. Summaries
`nomic-embed-text-v1.5-middle-20261123-163657-summary.json` (SHA-256
`8c2f009d45dcee4984a05ebd8c881debd0fc2bb3f706fd94a58eb7ee7c928d3b`) and
`Alibaba-gte-multilingual-base-middle-20261123-163902-summary.json` (SHA-256
`ada4268e16f1167097f99ff8fdd07e28a6969e01b445f0b5afd8ddd4fde525e8`) under
`.plans/bert/bench-results/`.

### MiniLM host attention pruning (2026-11-23 run, recorded now)

Speedups against the bracketing single-worker controls. The controls drifted
8–17%, so treat the ratios as provisional.

| Case | Query pruning | Query and key pruning | Compact scores | Compact scores with 64-token route |
|---|---:|---:|---:|---:|
| 64 × 1 | 1.39 | 1.43 | 1.58 | 1.59 |
| 64 × 4 | 1.60 | 1.68 | 2.04 | 3.59 |
| 256 × 1 | 1.10 | 1.00 | 1.16 | 0.98 |
| 256 × 4 | 1.11 | 1.02 | 1.16 | 1.14 |

Summary `minilm-query-pruning-20261123-163140-summary.json`, SHA-256
`cc172ca4b3f3e6a1a40b29f63cd2be1d93f0bfd43781e920700b5433a6720f72`.

### Attention images for MiniLM and BGE

The equal-tile 12 × 32 images no longer fault: every dispatch completed, at 0.6 ms
(256) and 1.3 ms (512) warm. Native-BF16 builds of both 12 × 32 capacities built
and verified their manifests. Device results, worst-head relative L2:

| Image | Synthetic half / full keys | Captured first / last layer |
|---|---:|---:|
| 12 × 32 at 256, BFP16 | 0.0342 / 0.0310 | 0.0178 / 0.0214 |
| 12 × 32 at 256, native BF16 | 0.0319 / 0.0260 | 0.0092 / 0.0200 |
| 12 × 32 at 512, BFP16 | 0.0309 / 0.0269 | 0.0174 / 0.0121 |
| 12 × 32 at 512, native BF16 | 0.0339 / 0.0269 | 0.0096 / 0.0111 |
| 16 × 64 at 512, native BF16 | 0.0304 / 0.0292 | 0.0136 / 0.0095 |

All runs were finite and bit-repeatable, with minimum sampled row cosine above 0.9987.
Native BF16 roughly halves the error on real captures. It leaves the synthetic
N(0, 0.5) case at the 0.03 limit. The validated 12 × 64 image scored 0.024–0.026
on the same check. The limit was not changed. Raw log `hardware-attention-native.log`,
SHA-256 `3d061e76ec3cc51045b47e76080e282dbfdf2ce634cb61d379f369aa122ca043`.

End to end through Phlegm HTTP with NPU attention, all four encoders matched the
publisher CPU model on single and batch-4 fixtures up to their limits. The limit
plus one returned HTTP 400. Worst cosines: MiniLM 0.999466, BGE-small 0.999798,
BGE-base 0.999483 (12 × 64 image), BGE-large 0.999625. Raw log
`e2e-attention-native.log`, SHA-256
`00a13104be405b401b55ccfa6ec8fff5f533123f0645a1fbdface5a7e6517645`.

Full-context `phlegm bench embed`, host / NPU / host bracketing, seven runs after
two warm-ups, controls within 3.4%. The attention stage is the median of host
attention plus softmax, or of NPU attention plus its I/O.

| Model | Case | Host ms | NPU attention ms | Speedup | Attention stage, host → NPU ms |
|---|---|---:|---:|---:|---|
| MiniLM | 256 × 1 | 10.8 | 40.2 | 0.27 | 3.1 → 16.2 |
| MiniLM | 256 × 4 | 26.6 | 60.6 | 0.44 | 10.5 → 28.7 |
| BGE small | 512 × 1 | 46.8 | 97.8 | 0.48 | 21.8 → 42.2 |
| BGE small | 512 × 4 | 162.3 | 204.7 | 0.79 | 90.3 → 104.7 |
| BGE base | 512 × 1 | 71.1 | 103.5 | 0.69 | 34.7 → 36.5 |
| BGE base | 512 × 4 | 266.7 | 246.8 | 1.08 | 145.2 → 97.3 |
| BGE large | 512 × 1 | 312.0 | 299.1 | 1.04 | 180.2 → 117.9 |
| BGE large | 512 × 4 | 1,078.5 | 884.8 | 1.22 | 643.3 → 396.4 |

The attention dispatch is 0.6–1.3 ms in the harness, but the served stage costs
2.7 ms per MiniLM layer at batch one. Each layer switches from the projection
xclbin to the attention xclbin and back. R-0003 and R-0008 put one switch at
0.45–3.4 ms. Until attention shares the projection image or one full ELF, host
attention stays selected for MiniLM, BGE-small and BGE-base at batch one.
Summary `attention-bench-summary.txt`, SHA-256
`2efc4546b03777bf62eba6dfcaf3b187dfd2a14b7c603005ae5361eef22dcef6`.

### Live Phlegm gates

- Nomic Q8_0, 8,192-position pack, NPU attention: 2,048 → 8,192 → 2,048 tokens passed
  at widths 64–768 with minimum cosine 0.996409. The ordered batch of two was
  byte-identical, and 8,193 tokens returned HTTP 400. Single requests took 1.36–1.52 s.
  Raw log `phlegm-nomic-q8-20261128.log`, SHA-256
  `a715c5211707f67233cd7a7b1c57e6b056adaf72a97736c38fce7c88dc035f99`.
- The first attempt failed the final 2,048-token leg at cosine 0.956. The worker
  returned identical bytes for that input before and after the 8,192 request. The
  CPU reference was at fault. Transformers resets its dynamic rotary base only for
  inputs below 2,048 tokens. An exact 2,048-token call after an 8,192-token call
  therefore kept the scaled base (CPU self-cosine 0.939820). `check.py` now resets
  the rotary state before each reference call. The same sequence then gave CPU
  self-cosine 1.0.
- GTE Q8_0 with the sparse head: 13-, 12- and 8,192-token inputs kept every positive
  token ID (8, 7 and 54). Sparse cosines were 0.999957, 0.999996 and 0.999841, with
  maximum score differences of 0.0292, 0.0067 and 0.0486. Raw log
  `phlegm-gte-q8-sparse-20261128.log`, SHA-256
  `a5b9382c0179356b3065b60ec1c6098e45e165d1c94aaab01ceff95495c69fa4`.

### Length tiers in Phlegm

Phlegm now takes any number of shorter routes: `--embed-short-design` plus a
`;`-separated `--embed-mid-design` list with a matching `--embed-mid-attention`
list. The smallest route that fits takes the whole request. Each route is one
resident worker with its own hardware context, so a route change costs one
context switch per request, not per layer.

Bracketed against the route without the new tier, five runs after one warm-up:

| Model | Case | Without the tier, ms | With the tier, ms | Speedup |
|---|---|---:|---:|---:|
| Nomic | 512 × 4, adding 512 | 5,322 | 299.7 | 17.8 |
| GTE | 512 × 4, adding 512 | 6,340 | 374.9 | 16.9 |
| Nomic | 1,024 × 1, adding 2,048 | 1,380 | 346.1 | 3.99 |
| Nomic | 2,048 × 4, adding 2,048 | 5,533 | 1,140.9 | 4.85 |
| GTE | 1,024 × 1, adding 2,048 | 1,656 | 407.2 | 4.07 |
| GTE | 2,048 × 4, adding 2,048 | 6,669 | 1,437.8 | 4.64 |

Cases on the unchanged tiers stayed within 0.95–1.04. The 2,048 projection view
is derived from the 512 image (`shared-seq2048`), and its attention image is
`attention-validated-2048`. Summaries `three-tier-summary.txt` (SHA-256
`d1e290fdbe515ec8f0b3fd07db2b07735d34b141d495ce4a487d6fdb48fa6adf`) and
`four-tier-summary.txt` (SHA-256
`6f52327a88408be0df74a9efffa78c89f523134a7eecfde34a24fdeb7df610fd`).

Through HTTP on the four-tier route, Nomic matched the publisher CPU model at
64, 512, 1,024, 2,048 and 4,096 tokens, batches one and four, with worst cosine
0.996600. GTE matched at the same lengths and batches with worst cosine 0.999054. Raw records
`tier-parity-all.log`, SHA-256
`2ce8ce643439252821264f82caae843ce5172355bbfa98af6296bcee0537441c`.

### Production routes and context sweep

Each model served its Q8_0 GGUF through the Phlegm cache, `phlegm bench embed`,
five runs after one warm-up, under an Arbiter `--measure` hold. The CPU column is
the publisher model in FP32 PyTorch with four threads (three runs to 512 tokens,
one run above). Routes:

| Model | Routes (context: attention) |
|---|---|
| MiniLM | 64: host, 256: host |
| BGE small | 64: host, 512: host |
| BGE base | 64: host, 512: host |
| BGE large | 64: host, 512: NPU (16 × 64 native BF16) |
| Nomic, GTE | 64: host, 512: NPU, 2,048: NPU, 8,192: NPU |

The sweep ran before the 2,048 tier existed. Its 1,024–4,096 rows for Nomic and
GTE used the 8,192 design; the tier table above gives the current 1,024 and 2,048
figures. Medians in ms:

| Model | Tokens × batch | Phlegm | CPU | CPU / NPU |
|---|---|---:|---:|---:|
| MiniLM | 64 × 1 / 64 × 16 | 8.8 / 23.2 | 11.1 / 121.5 | 1.26 / 5.24 |
| MiniLM | 256 × 1 / 256 × 16 | 12.4 / 104.4 | 35.3 / 519.5 | 2.85 / 4.98 |
| BGE small | 64 × 1 / 64 × 16 | 18.4 / 58.7 | 21.3 / 236.2 | 1.15 / 4.02 |
| BGE small | 512 × 1 / 512 × 16 | 73.8 / 907.1 | 143.9 / 2,265.7 | 1.95 / 2.50 |
| BGE base | 64 × 1 / 64 × 16 | 25.6 / 94.2 | 58.9 / 873.7 | 2.30 / 9.28 |
| BGE base | 512 × 1 / 512 × 16 | 107.4 / 1,373.4 | 474.9 / 7,727.2 | 4.42 / 5.63 |
| BGE large | 64 × 1 / 64 × 16 | 72.6 / 300.9 | 240.0 / 3,073.9 | 3.31 / 10.21 |
| BGE large | 512 × 1 / 512 × 16 | 329.0 / 3,367.3 | 1,718.4 / 26,477.3 | 5.22 / 7.86 |
| Nomic | 64 × 1 / 64 × 16 | 29.9 / 103.2 | 95.4 / 1,237.8 | 3.19 / 12.00 |
| Nomic | 512 × 1 / 512 × 16 | 126.6 / 1,036.3 | 647.1 / 10,643.6 | 5.11 / 10.27 |
| Nomic | 2,048 × 1 (2,048 tier) | 351.3 | 3,225.5 | 9.18 |
| Nomic | 8,192 × 1 | 1,552.0 | 22,226.4 | 14.32 |
| GTE | 64 × 1 / 64 × 16 | 44.2 / 144.0 | 89.2 / 1,248.3 | 2.02 / 8.67 |
| GTE | 512 × 1 / 512 × 16 | 153.8 / 1,253.0 | 673.8 / 10,554.0 | 4.38 / 8.42 |
| GTE | 2,048 × 1 (2,048 tier) | 474.7 | 3,064.7 | 6.46 |
| GTE | 8,192 × 1 | 1,764.4 | 22,103.5 | 12.53 |

Every length and batch in the sweep, 128 and 256 tokens included, is in
`final-matrix-summary.md` (SHA-256
`41dae3c8a215f21189b41b7085fa04322144361f2711a08c7ed516c6a2ad87a0`). CPU records
`cpu-sweep-20261128.jsonl` (SHA-256
`ee679b0a9b51006d5aac17cb1e8e7d439fffa30ec755186e0be1448b7b2dd116`). The six
reports are `*-final-20261128-*.json` under `.plans/bert/bench-results/`.

Stage costs at each model's largest case, median ms of one encoder call:

| Model, case | Encode | NPU projection + sync | NPU attention | Host attention + softmax | Host norm | Conversion and bias | Other host |
|---|---:|---:|---:|---:|---:|---:|---|
| MiniLM 256 × 16 | 101.5 | 34.3 | — | 39.5 | 5.4 | 14.5 | input 3.8, pooling 0.7 |
| BGE small 512 × 16 | 904.3 | 276.6 | — | 516.0 | 30.0 | 76.0 | input 6.7 |
| BGE base 512 × 16 | 1,369.2 | 350.0 | — | 828.2 | 58.9 | 114.1 | input 9.1 |
| BGE large 512 × 16 | 3,362.5 | 1,146.8 | 1,318.2 | — | 156.7 | 299.1 | attention I/O 411.9, input 10.3 |
| Nomic 8,192 × 4 | 6,126.9 | 1,630.1 | 2,776.0 | — | 249.6 | 509.3 | attention I/O 770.4, rotary 106.3, input 37.0, pooling 8.3 |
| GTE 8,192 × 4 | 7,028.3 | 1,661.3 | 2,758.7 | — | 246.1 | 1,428.6 | attention I/O 741.4, rotary 97.3, input 46.2 |

Host stages: tokenization and input preparation, embedding lookup (in input
preparation), LayerNorm, GELU or SwiGLU (fused in conversion and bias), rotary
transforms, attention for the three models that keep host attention, attention
packing and unpacking, and pooling.

### One hardware context per tier (full ELF)

`npu_offload/gemm_rtp/compose_bert_elf.py` composes a tier's GEMM design set and its attention image
into one full ELF with configure kernels per set and one attention head per valid length. Its output
directory is also an attention directory; the worker (`src/open_npue`, `npue_worker.cpp`) runs both
sets through one hardware context when it finds `full.elf`, and drops its cached set at each request
because another worker's context may have run in between (F-0159). Seven ELFs: MiniLM 256, BGE small,
base and large 512, and the gated family at 512, 2,048 and 8,192 (3.9-12 MB, 35-66 s each).

In the pyxrt layer-walk probe (BGE-base 512, 12 layers) the switch cost fell from 4.70 to 1.41 ms per
layer at batch one and from 6.52 to 1.40 ms at batch four. Through Phlegm HTTP all six encoders kept
their worst cosines (MiniLM 0.999466, BGE small 0.999798, base 0.999483, large 0.999625, Nomic 0.996600,
GTE 0.999054) with HTTP 400 at the limit plus one. Raw log `e2e-full-elf.log`, SHA-256
`efd349ae274a85b20e60648f06ecc57f1e8e3a8f432c30885381c4b70616d52d`.

Bracketed against the production route (host attention for MiniLM and BGE small/base, two xclbins for
BGE large, Nomic and GTE), every length above 64 tokens, speedups of the ELF route:

| Model | Shortest in tier, batch 1 / 16 | At the tier limit, batch 1 / 16 |
|---|---|---|
| MiniLM (256) | 0.47 / 0.48 (128) | 0.61 / 0.74 |
| BGE small (512) | 0.50 / 0.56 (128) | 0.90 / 1.26 |
| BGE base (512) | 0.67 / 0.81 (128) | 1.24 / 1.59 |
| BGE large (512) | 1.35 / 1.04 (128) | 1.33 / 1.01 |
| Nomic | 1.54 / 1.04 (128) | 1.50 / 1.05 (512); 1.17 (2,048 x 1); 1.03 (4,096 x 1) |
| GTE | 1.28 / 0.97 (128) | 1.22 / 1.03 (512); 1.11 (2,048 x 1); 1.02 (4,096 x 1) |

NPU attention costs the full tier capacity: the kernel computes every key chunk and masks the padded
keys. Host attention skips padded rows, so it still wins for short inputs inside a tier and for MiniLM,
where six layers of configures (about 8 ms) alone exceed its host attention. Summaries
`elf-bench-summary.txt` (SHA-256 `30d07b4c2bb7b8405c58a4d90c23b6e2a0042e339d51612604249f3532822496`) and
`elf-bench-long-summary.txt` (SHA-256 `badf1805ad4b4b02c73aef224367a3459c218bd2e51b451da901078f30118330`).

### Fused int8 encoder for MiniLM and the three BGE models (2026-11-29)

`open_kernels/designs/bert_fused` runs every layer of an encoder on the cores in one dispatch: the input
LayerNorm, the projections (int8 weights with a bf16 scale per output row, 16-bit activation codes),
attention with a running maximum per row, the GELU table, residuals and both LayerNorms. The host keeps
tokenization, the embedding gather, pooling and the unit norm. Design, formats and failed approaches:
[the design README](../../open_kernels/designs/bert_fused/README.md). Requirement `OPEN-BERT-FUSED`.

Width 384 uses 32 cores and 256 tokens a dispatch. Widths 768 and 1024 use 16 cores, each with the data
memory of its north neighbour, and 128 tokens a dispatch. Longer inputs run as slots that take turns on
the cores, with the states in DDR between phases. No encoder layer of these four models runs on the host
any more:

| Model | Graphs (Phlegm tiers) |
|---|---|
| MiniLM | 256 tokens |
| BGE-small | 256 tokens; 512 tokens as two slots |
| BGE-base | 128 tokens; 256 tokens as two slots; 512 tokens as four slots |
| BGE-large | 128 tokens; 256 tokens as two slots; 512 tokens as four slots |

A model's graphs read one pack. Each text takes whole cores of a dispatch, so its vector is
bit-identical alone or in a batch, and several short texts share a dispatch. Phlegm `3c2d8d6` reads
fused designs in the benchmark.

Cosine to the publisher FP32 model, Q8_0 GGUF weights:

| Model | NPU check | Phlegm HTTP |
|---|---|---|
| MiniLM | minimum 0.99899, mean 0.99927 (46 texts, 13 to 256 tokens) | worst 0.99910 (64, 64 x 4, 128, 256) |
| BGE-small | minimum 0.99966, mean 0.99974 (30 texts, 27 to 512 tokens) | worst 0.99966 (64 to 512, seven lengths) |
| BGE-base | minimum 0.99947, mean 0.99967 (26 texts, 27 to 512 tokens) | worst 0.99947 (64 to 512, eight lengths) |
| BGE-large | minimum 0.99955, mean 0.99970 (22 texts, 16 to 512 tokens) | worst 0.99955 (64 to 512, eight lengths) |

All Phlegm runs returned HTTP 400 above the limit and repeated a 64-token request bit for bit after a
full-context request. On the GEMM route the worst cosines were 0.999466, 0.999798, 0.999483 and 0.999625.

`phlegm bench embed`, bracketed (GEMM route before and after, geometric mean), five runs for MiniLM and
three for the others, Arbiter `--measure`, quiet machine (2% CPU). The control drifted at most 5.9%
(BGE-large: 9.9% in one case). The GEMM route of BGE-large has NPU attention. Milliseconds, GEMM route /
fused route (ratio):

| Tokens x batch | MiniLM | BGE-small | BGE-base | BGE-large |
|---|---|---|---|---|
| 64 x 1 | 6.98 / 1.48 (0.21) | 16.03 / 4.24 (0.26) | 21.40 / 7.80 (0.36) | 62.30 / 20.49 (0.33) |
| 64 x 4 | 8.57 / 2.14 (0.25) | 17.75 / 4.79 (0.27) | 25.00 / 15.83 (0.63) | 70.66 / 40.66 (0.58) |
| 64 x 16 | 19.66 / 6.42 (0.33) | 44.32 / 13.77 (0.31) | 71.30 / 55.01 (0.77) | 241.98 / 155.35 (0.64) |
| 128 x 1 | 10.89 / 1.54 (0.14) | 27.52 / 3.54 (0.13) | 38.15 / 8.59 (0.23) | 288.57 / 20.79 (0.07) |
| 128 x 4 | 17.65 / 3.06 (0.17) | 74.69 / 6.51 (0.09) | 126.18 / 27.06 (0.21) | 873.16 / 76.56 (0.09) |
| 128 x 16 | 60.51 / 11.76 (0.19) | 289.38 / 23.80 (0.08) | 507.80 / 102.68 (0.20) | 2,978.26 / 300.31 (0.10) |
| 256 x 1 | 10.50 / 1.71 (0.16) | 31.53 / 4.02 (0.13) | 45.72 / 19.15 (0.42) | 285.79 / 48.20 (0.17) |
| 256 x 4 | 26.00 / 5.73 (0.22) | 95.05 / 12.06 (0.13) | 154.00 / 67.91 (0.44) | 909.14 / 182.62 (0.20) |
| 256 x 16 | 93.61 / 21.68 (0.23) | 367.82 / 43.29 (0.12) | 618.73 / 262.91 (0.43) | 3,026.05 / 721.56 (0.24) |
| 512 x 1 | | 47.01 / 12.76 (0.27) | 68.19 / 39.06 (0.57) | 295.23 / 107.16 (0.36) |
| 512 x 4 | | 161.32 / 36.33 (0.23) | 253.29 / 145.71 (0.58) | 947.18 / 412.79 (0.44) |
| 512 x 16 | | 643.52 / 137.49 (0.21) | 992.65 / 574.37 (0.58) | 3,148.14 / 1,641.96 (0.52) |

Host stages of the fused route (medians of the same runs):

| Case | Round trip | NPU | Sync | Input preparation (gather) | Pooling |
|---|---:|---:|---:|---:|---:|
| MiniLM 256 x 1 | 1.71 ms | 1.24 | 0.03 | 0.05 | 0.03 |
| MiniLM 256 x 16 | 21.68 ms | 16.52 | 0.34 | 0.72 | 0.67 |
| BGE-small 512 x 1 | 12.76 ms | 11.20 | 0.12 | 0.25 | 0.00 |
| BGE-base 128 x 1 | 8.59 ms | 6.90 | 0.07 | 0.06 | 0.01 |
| BGE-base 512 x 1 | 39.06 ms | 36.64 | 0.16 | 0.28 | 0.01 |
| BGE-base 512 x 16 | 574.37 ms | 547.05 | 2.29 | 5.96 | 0.10 |
| BGE-large 128 x 1 | 20.79 ms | 18.87 | 0.11 | 0.17 | 0.01 |
| BGE-large 512 x 1 | 107.16 ms | 103.53 | 0.12 | 0.50 | 0.01 |
| BGE-large 512 x 16 | 1,641.96 ms | 1,612.20 | 2.52 | 7.73 | 0.11 |

The rest of a round trip is tokenization and the JSON exchange. One dispatch with fixed inputs through
pyxrt (median): MiniLM 1.3 ms (1.01 to 1.04 ms with every kernel stubbed), BGE-small 2.4 to 3.1 ms at
256 tokens and 7.9 to 8.5 ms at 512, BGE-base 6.2 to 7.0 ms at 128 tokens, 15.4 to 17.3 ms at 256 and
35.2 to 35.9 ms at 512, BGE-large 18.9 ms at 128 tokens and 101.5 ms at 512. The weight stream is the
floor (113 MB for BGE-base, 305 MB for BGE-large): a slot graph sends each layer's weights once per slot.
Program sizes are 13,696 to 15,040 bytes of 16,384.

Machine metadata in these reports comes from the 2026-11-28 report of the same host
(`--machine-info`): WMI queries stalled on 2026-11-29. Evidence in `.plans/bert/fused/`:

| File | SHA-256 |
|---|---|
| `bench/ST-all-MiniLM-L6-v2-20261129-145350-fused.json` | `1fb8a075deec1b9ed269ae374b43236d2a12a5c4205ed53522f4ec190c25d414` |
| `bench/BAAI-bge-small-en-v1.5-20261129-145331-fused.json` | `79053c82e868ae4756da41f79966ee3d5547bd088da2f6b30e67f2ee80533f7a` |
| `bench/BAAI-bge-base-en-v1.5-20261129-145242-fused.json` | `73a0114d45a0c6d2ebd0aeb9d35ffc824a18b0043d56c5ad33efb6e68b04f108` |
| `bench/BAAI-bge-large-en-v1.5-20261129-150514-fused.json` | `36ee532969a097e92a7d8fbc6766cfc8185e69eabd800c8201d056375b0b22e2` |
| `e2e-all-minilm-l6-v2.log` | `ba06d014cab91182ec1e356d34d3286d815ee544b464a798fe39c18c59d74e3a` |
| `e2e-bge-small-en-v1.5.log` | `201f12e315865f32ee7a23f4ebc4a3ffa9c2bce3fd0f4f74396654170dfa40c2` |
| `e2e-bge-base-en-v1.5.log` | `609abfda6199e47c525f29449eea89329e21c0c5d8e7c8df6468e8b67441fa63` |
| `e2e-bge-large-en-v1.5.log` | `732809672816e369031c783013f87dae6eb1ec51e7f3cee7766bc341debf7599` |

The NPU checks are `check-minilm.json`, `check-bge-small-512.json`, `check-bge-base-512.json` and
`check-bge-large-512.json`.

### Fused encoder for Nomic and GTE to 512 tokens (2026-11-29)

The wide graph of `open_kernels/designs/bert_fused` has two build options for these models (design
README, "Rotary positions and the gated FFN"). Rotary positions: the cores rotate Q and K from a table of
cos and sin values that the host sends with the states. Gated FFN: a group is the gate projection (SiLU
table for Nomic, GELU table for GTE), the up projection times the gate result, and the down projection. A
layer has 16 projections, the weight stream is 151.2 MB, and the programs are 15,376 to 15,664 bytes of
16,384. Requirement `OPEN-BERT-FUSED` now covers both models.

No encoder layer of Nomic or GTE runs on the host for inputs to 512 tokens. Phlegm tiers: 128 tokens
(short), 256 tokens as two slots, 512 tokens as four slots, then the GEMM designs for 2,048 and 8,192
tokens. The three fused tiers read one pack (Phlegm `321616e`). The worker reads GTE text through the
XLM-R tokenizer, computes GTE sparse output from the final states, and serves Nomic prompts and the
reduced dimensions of both models on this route (open-kernels `ee62be5`).

Cosine to the publisher model:

| Model, weight source | NPU check, to 128 tokens | NPU check, to 512 tokens | Phlegm HTTP, fused tiers (64 to 512) | Phlegm HTTP, GEMM tiers (513, 2,048, 8,192) |
|---|---|---|---|---|
| Nomic, Q8_0 GGUF | minimum 0.99615, mean 0.99698 (40 texts) | minimum 0.99531, mean 0.99658 (30 texts) | worst 0.99671 | worst 0.99641 |
| Nomic, F16 GGUF | minimum 0.99727, mean 0.99783 | minimum 0.99658, mean 0.99751 | worst 0.99749 | worst 0.99740 |
| GTE, Q8_0 GGUF | minimum 0.99869, mean 0.99922 (40 texts) | minimum 0.99869, mean 0.99914 (30 texts) | worst 0.99906 | worst 0.99918 |

Each Phlegm run covered 64, 64 x 4, 128, 129, 256, 257, 384, 512, 513, 2,048 and 8,192 tokens, returned
HTTP 400 above the limit, and repeated a 64-token request bit for bit after a full-context request. In
the NPU checks a text's vector is bit-identical alone or in a batch.

Through the worker (F16 pack for Nomic): text input with the prompt gives the vectors of the same token
IDs bit for bit; Nomic at 256 and 64 dimensions has minimum cosine 0.99727 and 0.99779 to the publisher's
reduced vectors, GTE at 256 dimensions 0.99872; GTE sparse output has minimum cosine 0.99805 to the
publisher's sparse vectors at inputs to 128 tokens and 0.99837 to 512 tokens (token sets overlap by 0.978
or more), and it is the same alone or in a batch.

Through Phlegm HTTP on the fused tiers (64, 128, 256 and 512 tokens, Q8_0 GGUFs): GTE at 128, 256 and
512 dimensions has worst cosine 0.99918 to the publisher's reduced vectors, and GTE sparse output has
worst cosine 0.99963 to the publisher's sparse vectors, with the dense vector unchanged by the option.
Nomic at 64, 128, 256 and 512 dimensions has worst cosine 0.99678. All reduced vectors have unit norm.

Weight source. The fused encoder makes int8 rows from the GGUF's weights, so a Q8_0 source quantizes
twice. For Nomic the F16 GGUF from the publisher (`nomic-ai/nomic-embed-text-v1.5-GGUF`, SHA-256
`f7af6f66802f4df86eda10fe9bbcfc75c39562bed48ef6ace719a251cf1c2fdb`) raises the minimum at 512 tokens from
0.99531 to 0.99658, and the GEMM tiers also gain (0.99641 to 0.99740 worst). `pack_gguf.py` accepts F16
and F32 GGUFs for the fused route and for Nomic's GEMM route. The CPU models show that the loss is in the
weights, not in the fused activation arithmetic: an fp64 encoder with the same int8 rows gives the same
cosine (0.99745 against 0.99741). GTE has no F16 GGUF yet (`convert_gte_gguf.py` writes Q8_0 only).

GTE token rows. On a 509-token text, 15 of 509 final token states on the NPU are under cosine 0.99 to the
publisher. The Q8_0 GGUF's own weights with exact arithmetic give 10 such rows, so 8-bit weights cause
them, not the kernels. The CLS vector and the sparse output keep their cosine (table and paragraph above).

`phlegm bench embed`, bracketed (GEMM route before and after, geometric mean), three runs, Q8_0 GGUF,
Arbiter measure hold. The control drifted at most 6.1%. Milliseconds, GEMM route / fused tiers
(ratio):

| Tokens x batch | Nomic | GTE |
|---|---|---|
| 64 x 1 | 30.28 / 9.54 (0.32) | 40.73 / 10.89 (0.27) |
| 64 x 4 | 36.07 / 20.31 (0.56) | 47.13 / 20.03 (0.43) |
| 64 x 16 | 109.08 / 70.55 (0.65) | 142.48 / 70.46 (0.49) |
| 128 x 1 | 115.74 / 10.49 (0.09) | 136.25 / 10.58 (0.08) |
| 128 x 4 | 259.06 / 35.53 (0.14) | 323.76 / 37.01 (0.11) |
| 128 x 16 | 863.21 / 136.32 (0.16) | 1,095.04 / 134.86 (0.12) |
| 256 x 1 | 116.03 / 24.92 (0.21) | 135.90 / 24.97 (0.18) |
| 256 x 4 | 265.90 / 85.62 (0.32) | 339.34 / 87.78 (0.26) |
| 256 x 16 | 920.62 / 331.17 (0.36) | 1,146.71 / 334.02 (0.29) |
| 512 x 1 | 120.18 / 49.77 (0.41) | 142.48 / 50.53 (0.35) |
| 512 x 4 | 287.86 / 185.46 (0.64) | 363.15 / 187.20 (0.52) |
| 512 x 16 | 1,005.71 / 728.90 (0.72) | 1,199.09 / 733.64 (0.61) |

The fused tiers are faster in all 24 cases: 1.4 to 11 times for Nomic and 1.6 to 13 times for GTE. The
GEMM route had tiers of 64, 512, 2,048 and 8,192 tokens, so a 128-token input ran on its 512-token tier
in 48 dispatches (Nomic: projections 59.5 ms, attention 33.5 ms, conversion and bias 9.6 ms, host
LayerNorm 3.2 ms, host rotary 0.8 ms; GTE: projections 60.3 ms, attention 33.7 ms, conversion and bias
28.2 ms, host LayerNorm 3.3 ms, host rotary 1.1 ms).

Host stages of the fused tiers (medians of the same runs):

| Case | Round trip | NPU | Sync | Input preparation (gather, rotary table) | Pooling |
|---|---:|---:|---:|---:|---:|
| Nomic 128 x 1 | 10.49 ms | 8.59 | 0.10 | 0.08 | 0.11 |
| Nomic 256 x 1 | 24.92 ms | 21.97 | 0.12 | 0.13 | 0.20 |
| Nomic 512 x 1 | 49.77 ms | 45.27 | 0.14 | 0.25 | 0.40 |
| Nomic 512 x 16 | 728.90 ms | 686.23 | 2.44 | 4.88 | 6.94 |
| GTE 128 x 1 | 10.58 ms | 8.12 | 0.05 | 0.06 | 0.01 |
| GTE 256 x 1 | 24.97 ms | 21.60 | 0.11 | 0.13 | 0.01 |
| GTE 512 x 1 | 50.53 ms | 45.29 | 0.15 | 0.24 | 0.01 |
| GTE 512 x 16 | 733.64 ms | 680.95 | 2.56 | 5.72 | 0.12 |

One dispatch with fixed inputs through pyxrt (median): Nomic 8.9 to 9.0 ms at 128 tokens and 44.1 to
44.2 ms at 512, GTE 8.5 ms and 43.9 ms. BGE-base and BGE-large gave bit-identical vectors with the rebuilt designs after the
kernel change (`regress-bge-*.json`).

Evidence in `.plans/bert/fused/`:

| File | SHA-256 |
|---|---|
| `bench/nomic-embed-text-v1.5-20261129-160458-fused.json` | `077991acd4a7febbedd237be7b4cd88a2ae5c3330ba3f76bb190f588d6e878a1` |
| `bench/nomic-embed-text-v1.5-20261129-160458-prod-before.json` | `c86110c30c825d598392c6352f675c00329c8c4d165b5a67d3b7fd814439b1c0` |
| `bench/nomic-embed-text-v1.5-20261129-160458-prod-after.json` | `d0c9c92ae62fae58fae82eb0c2d3b12eb84446c9f70cdf83088ab2aeaacb8df7` |
| `bench/Alibaba-gte-multilingual-base-20261129-160542-fused.json` | `a75137ab85d9e5e553167bcd11414371e0ffc784b0a696f3822a00da2945f25d` |
| `bench/Alibaba-gte-multilingual-base-20261129-160542-prod-before.json` | `28e02243f17edaeff35c1c3b05a611b9d2b5ba306019ab75fd29a477375f8271` |
| `bench/Alibaba-gte-multilingual-base-20261129-160542-prod-after.json` | `6576cc11ce4838d556b43ca29f693056e6e515dc83be900d0ae4e4f7f064c2e6` |
| `e2e-nomic-q8.log` | `7d66fc6bce4e3b85fb2036360808046f8d25115a3a0d3a1db8f7ea469cd27b76` |
| `e2e-nomic-f16.log` | `96cecfca19c99b52e5a048716451c90ec176b696226eeca0cf4a3d90a9fe6da5` |
| `e2e-gte.log` | `2f81f9ce11a831a0aaf0e15c7560c4a085ecdc2591ba4285de4ac3151e0db1cb` |
| `check-nomic-512.json` | `0e8d036ad34d238147f4801c396f60394404ba181ab54ac5edb0f81965784fb2` |
| `check-nomic-f16-512.json` | `ab0fb022b4c08554663b43c0f0de53478595fcea5a72db792b142a6937e4ca0e` |
| `check-gte-512.json` | `c9303ad054732dec0cc5ac6e9afabfe52e84405e581132f763bf3d1399809771` |
| `worker-nomic-512.log` | `a6f3b7e060e717a27fba3d7ff3a68c5d6adde90e034e55e6c8822200816d3d52` |
| `worker-gte-128.log` | `8c4fcdafe4a61ae101e1564eea01770f1007df55d398eb4e7929c29aab097ebe` |
| `e2e-features-gte.log` | `de0d92c0d8c077af942d9bd95023ef34675b02b8571059131d3f2b6430c8e977` |
| `e2e-features-nomic.log` | `0c26dbb2dc96a07c5f1075cd4b26e19bfa3159e26198e80fcb120e7808e03107` |
| `worker-gte-512.log` | `94ed57ecca0d39085fcd65e780c9d277625bc0ddb789d2dd3235fbd081d35e61` |

### Slot graphs for 1,024 and 2,048 tokens: GTE to 2,048, Nomic to 1,024 (2026-11-29)

The wide slot graph now builds with 8 and 16 slots (`--slots 8|16`). The limit was a table of all segment
IDs on each core. Now a core keeps its own eight IDs, and each K/V place carries its eight keys' IDs in
the unused bytes after its head; the host writes them once a dispatch (design README, Wide). The change
is bit-exact: the four-slot graphs of Nomic, BGE-base and BGE-large give the same vectors as before.

An earlier estimate in this document said that sixteen slots would bring little. It was wrong: it did not
count the tier padding. An input of 513 to 1,024 tokens ran on the 2,048-token GEMM tier.

NPU checks, cosine to the publisher model (minimum, mean) and one dispatch through pyxrt:

| Model, weight source | 8 slots, inputs to 1,024 tokens | 16 slots, inputs to 2,048 tokens |
|---|---|---|
| GTE, Q8_0 GGUF | 0.99889, 0.99919, 105.9 ms | 0.99892, 0.99914, 286.7 ms |
| Nomic, F16 GGUF | 0.99637, 0.99725, 106.1 ms | 0.99526, 0.99688, 287.0 ms |
| Nomic, Q8_0 GGUF | 0.99497, 0.99626, 105.4 ms | 0.99355, 0.99572, 287.4 ms |

Decisions from these numbers:

- GTE uses fused tiers to 2,048 tokens: 128, 256, 512, 1,024 and 2,048. Only its 8,192 tier is on the
  GEMM route.
- Nomic's int8 rows lose more cosine as the input grows. From the Q8_0 GGUF its fused tiers stop at 512
  tokens (0.99497 at 1,024 is under the 0.995 bar). From the F16 GGUF they go to 1,024. Its 2,048 tier
  stays on the GEMM route in both cases: sixteen slots give 0.99526 against 0.99776 there, for about 1.2
  times the speed.
- The 8,192 tier stays on the GEMM route for both models: 64 slots would move about 58 GB a dispatch
  (from the byte counts; 16 slots move 7.3 GB in 287 ms), slower than the GEMM tier's 1.6 to 1.8 s.

Through the worker: GTE at 1,024 and 2,048 tokens has batch cosine 0.99889 and 0.99892, sparse cosine
0.99667 and 0.99689 minimum to the publisher, and the same vectors alone or in a batch; Nomic (F16) at
1,024 tokens has 0.99633.

Phlegm HTTP with the new tiers, worst cosine over 64 to 8,192 tokens (13 lengths, with 513, 1,024, 1,025
and 2,048): GTE 0.99889, Nomic from the F16 GGUF 0.99734, Nomic from the Q8_0 GGUF 0.99641 (fused to 512
only). BGE-base (0.99947) and BGE-large (0.99955) repeat their earlier values with the changed slot
protocol. GTE at 256 dimensions and GTE sparse output at 64, 512, 1,024 and 2,048 tokens: worst 0.99918
and 0.99946.

`phlegm bench embed`, bracketed as before, three runs, Arbiter measure hold. GTE from its Q8_0 GGUF with
fused tiers to 2,048; Nomic from the F16 GGUF with fused tiers to 1,024 (both routes read the F16 file).
The control drifted at most 6.8%. Milliseconds, GEMM route / new tiers (ratio):

| Tokens x batch | GTE | Nomic (F16) |
|---|---|---|
| 64 x 1 | 30.80 / 10.36 (0.34) | 25.24 / 10.46 (0.41) |
| 64 x 4 | 33.90 / 19.23 (0.57) | 28.42 / 19.40 (0.68) |
| 64 x 16 | 112.20 / 69.77 (0.62) | 90.96 / 69.77 (0.77) |
| 128 x 1 | 124.98 / 10.84 (0.09) | 108.54 / 10.39 (0.10) |
| 128 x 4 | 300.74 / 35.41 (0.12) | 254.74 / 35.33 (0.14) |
| 128 x 16 | 1,067.42 / 133.66 (0.13) | 861.73 / 134.03 (0.16) |
| 256 x 1 | 128.17 / 24.35 (0.19) | 112.97 / 24.27 (0.21) |
| 256 x 4 | 330.34 / 85.89 (0.26) | 263.30 / 86.36 (0.33) |
| 256 x 16 | 1,134.71 / 328.41 (0.29) | 956.37 / 329.51 (0.34) |
| 512 x 1 | 131.59 / 50.01 (0.38) | 112.04 / 48.97 (0.44) |
| 512 x 4 | 344.16 / 183.93 (0.53) | 270.39 / 183.16 (0.68) |
| 512 x 16 | 1,181.56 / 724.28 (0.61) | 1,035.59 / 723.83 (0.70) |
| 1024 x 1 | 375.61 / 115.10 (0.31) | 339.09 / 116.21 (0.34) |
| 1024 x 4 | 1,221.73 / 445.19 (0.36) | 1,026.57 / 449.47 (0.44) |
| 2048 x 1 | 405.45 / 306.54 (0.76) |  |
| 2048 x 4 | 1,282.91 / 1,198.69 (0.93) |  |

Above 512 tokens the new tiers are 1.1 to 3.3 times faster for GTE and 2.3 to 2.9 times faster for
Nomic. No case is slower.

Host stages of the new tiers (medians of the same runs):

| Case | Round trip | NPU | Sync | Input preparation | Pooling |
|---|---:|---:|---:|---:|---:|
| GTE 1,024 x 1 | 115.10 ms | 106.93 | 0.19 | 0.42 | 0.01 |
| GTE 2,048 x 1 | 306.54 ms | 290.13 | 0.33 | 0.81 | 0.01 |
| GTE 2,048 x 4 | 1,198.69 ms | 1147.61 | 1.48 | 3.84 | 0.03 |
| Nomic 1,024 x 1 | 116.21 ms | 109.78 | 0.20 | 0.38 | 0.97 |
| Nomic 1,024 x 4 | 449.47 ms | 429.20 | 0.83 | 1.59 | 3.92 |

Evidence in `.plans/bert/fused/`:

| File | SHA-256 |
|---|---|
| `bench/Alibaba-gte-multilingual-base-20261129-170717-fused.json` | `b21e47b864fc599eedf5a53a12880eb8e3274d732dbfa92d97f1806eab8e88ab` |
| `bench/Alibaba-gte-multilingual-base-20261129-170717-prod-before.json` | `6b041c0fac6edc9e3b65c2e42de887eaa31f83d33c4424787b3b5c08824b4cf0` |
| `bench/Alibaba-gte-multilingual-base-20261129-170717-prod-after.json` | `164d95e314b3582c34b01788d421ee3581e0132f9338447a6d87ea17d2c4a249` |
| `bench/nomic-embed-text-v1.5-20261129-170846-fused.json` | `dc18facedfda9ce49cd20511e7c704ea584abbf1fe12b58f9f2dab2bce8a0cad` |
| `bench/nomic-embed-text-v1.5-20261129-170846-prod-before.json` | `6ad89ed53ea99fcf88e5264349ed9d418d9e4e522abd11311c9973c9aa8b125a` |
| `bench/nomic-embed-text-v1.5-20261129-170846-prod-after.json` | `0482d82007fb09c2a3b904f1a044f22e5f3015da27cb8c98dc533440fd34de27` |
| `e2e-gte-2.log` | `3aa9c8798f9d44ac1091de8391d70f604c938a114bd8bb0cfd3a51d35d413688` |
| `e2e-nomic-f16-2.log` | `109c9e19e7ba5bad77b7b84b5975a7c273791de0c3f342218d7d0a8a9810af74` |
| `e2e-nomic-q8-2.log` | `d695c6e0b3947dc11a51de6a594f9c5cd28bef26351fda98f266cc9d84792409` |
| `e2e-bge-base-2.log` | `f7f82be726c0705cdeb8bdb03326c619e8e24e2e5f82535d5e49d2b16ba5ae82` |
| `e2e-bge-large-2.log` | `d1042427aace3439f184562c1ff93d00a4744984f460064c69c2be9455d36338` |
| `e2e-features-gte-2.log` | `63579f6c0140f1ca81b314d78dc50b16abc98a7f6d8701d623ba9d681dada38c` |
| `check-gte-1024.json` | `c558fc6f16219489ce348b84723cdab27c1bcff9a3962a447cbf3b78982c1bce` |
| `check-gte-2048.json` | `7d538826dc19bf96871c8c8c068f1cbf23c5b4650c6d06941d1421dc828af1ff` |
| `check-nomic-1024.json` | `59c103f5de00d03beaeaec7c733e7756b73b150262db447e9ad901c643e2b08d` |
| `check-nomic-2048.json` | `eedf706e06064ed444d3b6362725bbac138ed74d23151ffa713f0a69bf1e18f3` |
| `check-nomic-f16-1024.json` | `966edcd56008aa427058833b301929ca062e94cd95db8abd3e19cdf3df7f8047` |
| `check-nomic-f16-2048.json` | `b889023a0ececf315938b88c7109005de1d5b29d046ebe0e7d394236b54b16ff` |
| `worker-gte-2048.log` | `7cfcd3912cf8b2c4bddbd354767ab3e54f02466343e10838b844d022e7b417ce` |
| `worker-nomic-1024.log` | `de55e2c37cfb56347e8de6b03c7a6cad1afb345ae376227856a8acdd786f6558` |

### Owner decisions and the tier table (2026-11-29)

The owner decided two open points on 2026-11-29.

1. Nomic ships from its Q8_0 GGUF. The F16 file was judged too large. Nomic's fused tiers therefore stop at
   512 tokens, and its eight-slot graph is not used. The F16 measurements above stay as evidence.
2. The GEMM tiers that are left change to the one-context ELF route. The measurement below supports this
   for Nomic's 2,048 tier. It does not support it for the 8,192 tier, so that tier stays on two contexts
   until the owner confirms (see the warm-up table).

| Model | Fused tiers (all layers on the NPU) | GEMM tiers |
|---|---|---|
| MiniLM | 256 | none |
| BGE-small | 256; 512 | none |
| BGE-base, BGE-large | 128; 256; 512 | none |
| GTE | 128; 256; 512; 1,024; 2,048 | 8,192 (two contexts) |
| Nomic (Q8_0 GGUF) | 128; 256; 512 | 2,048 (full ELF); 8,192 (two contexts) |

`phlegm bench embed`, bracketed, three runs, Arbiter measure hold, fused tiers in both runs. The control
drifted at most 2.7%. Milliseconds, two-context GEMM tiers / full-ELF GEMM tiers (ratio):

| Tokens x batch | Nomic | GTE |
|---|---|---|
| 1,024 x 1 | 352.89 / 258.61 (0.73) | fused tier |
| 1,024 x 4 | 1,014.27 / 1,008.86 (0.99) | fused tier |
| 2,048 x 1 | 361.29 / 264.17 (0.73) | fused tier |
| 2,048 x 4 | 1,124.45 / 1,073.76 (0.95) | fused tier |
| 4,096 x 1 | 1,428.69 / 1,395.33 (0.98) | 1,613.76 / 1,566.45 (0.97) |
| 4,096 x 4 | 5,659.88 / 5,538.67 (0.98) | 6,429.62 / 6,283.04 (0.98) |
| 8,192 x 1 | 1,525.35 / 1,502.33 (0.98) | 1,714.88 / 1,693.67 (0.99) |
| 8,192 x 4 | 6,070.92 / 5,967.40 (0.98) | 6,841.37 / 6,719.58 (0.98) |

Nomic inputs of 513 to 2,048 tokens gain on the ELF route at batch one (0.73) and little at batch four.
The 8,192 tier gains 2%.

Warm-up, one worker with single requests of the full tier length (`elf-warmup.py`, Nomic):

| Tier, route | Worker start | Request 1 | Request 2 | Requests 3 and 4 |
|---|---:|---:|---:|---:|
| 8,192, two contexts | 0.1 s | 1,554 ms | 1,503 ms | 1,506 and 1,493 ms |
| 8,192, full ELF | 12.9 s | 10,166 ms | 5,942 ms | 1,468 and 1,471 ms |
| 2,048, two contexts | 0.1 s | 335 ms | 322 ms | 329 and 324 ms |
| 2,048, full ELF | 1.1 s | 691 ms | 476 ms | 276 and 283 ms |

On the ELF route the first two requests run the NPU kernels slowly (8,192 tier: attention 7.2 s and 2.9 s
against 0.69 s later, projections 2.5 s and 2.7 s against 0.35 s). A return to a tier after requests on
other tiers has no such cost (`e2e-latency.py`: 1,499 ms at 8,192 tokens after 2,048-token and 64-token
requests). For the 8,192 tier the ELF route costs about 26 s once per server start (12.8 s of start, 8.7 s
and 4.4 s on two requests) for 2% of steady time. For the 2,048 tier it costs 1.6 s once for 27%.

Phlegm HTTP with this tier table and the ELF route on the GEMM tiers: worst cosine 0.99641 for Nomic and
0.99889 for GTE over 13 lengths from 64 to 8,192 tokens, HTTP 400 above the limit, and a short request
repeated bit for bit after a full-context request.

Evidence in `.plans/bert/fused/`:

| File | SHA-256 |
|---|---|
| `bench/nomic-embed-text-v1.5-elf-tiers-20261129-172456-fused.json` | `b7f8156aa1c4954b1652984bd93fec164ff83ac462acd6e2f3bafecf8ca20f15` |
| `bench/nomic-embed-text-v1.5-elf-tiers-20261129-172456-prod-before.json` | `29df973605e0adb8d14f669ac31cb70ba8efd6e70cd293989bb6bc6e97bee113` |
| `bench/nomic-embed-text-v1.5-elf-tiers-20261129-172456-prod-after.json` | `7a11e081ada4e0f74d85a2de5bc9ffa1e4bfae049764457d65feb6af0cbb5d77` |
| `bench/Alibaba-gte-multilingual-base-elf-tiers-20261129-172900-fused.json` | `cde4fdb4cb3182636fe05308ed47a62ea8fec2dcb460a4196c50d68610a81801` |
| `bench/Alibaba-gte-multilingual-base-elf-tiers-20261129-172900-prod-before.json` | `f39af2e4c39c12255dceeb97da990616965c1ac1d2f47d6fed72555a79a6c36a` |
| `bench/Alibaba-gte-multilingual-base-elf-tiers-20261129-172900-prod-after.json` | `f4af1f24c2167e4376d5c1c19da039e70df48adb6b1923c939c95ba7a172481b` |
| `e2e-nomic-final.log` | `6c020015e80d4b0294b59609079409c45855d3095f6db7faa1267c3887757e9f` |
| `e2e-gte-final.log` | `3f9f6ecf3d4b60089da4cba6ede8d56af036f2f84f8dab04b47f2ecdca363aef` |

### What is left

- MiniLM and the three BGE models run on the fused encoder at all their lengths, GTE for inputs to
  2,048 tokens, and Nomic for inputs to 512 tokens (2026-11-29). Their host stages are tokenization,
  the embedding gather, the rotary table copy and pooling.
- On the GEMM route with host LayerNorm, conversion and bias: the 8,192 tier of GTE and Nomic, and
  Nomic's 2,048 tier. The reasons are measured (slot section above).
- Owner confirmation: the 8,192 tier on two contexts, against the general decision for the ELF route
  (warm-up table above). A warm-up at worker start would move the 26 s to the server start.
- Nomic loses cosine with input length on int8 rows from its Q8_0 GGUF. Weight rounding with
  calibration activations is the open way to more fused tiers for it.
- The fused word table is fp32 in the pack (GTE: 768 MB).
- Batches of short texts gain least on the wide graphs (BGE-base 64 x 16: 0.77): 128 tokens a dispatch
  hold two 64-token texts. The slot graphs send each layer's weights once per slot, so 512 tokens cost
  about 5.3 times 128.
- The fused dispatch is bound by its weight stream (1.0 of 1.26 ms for MiniLM). Each width-384 weight
  packet has 640 unused bytes, each width-768 pair 1,664, and the K/V return to all cores.
- GEMM route (Nomic, GTE): inputs between tiers pay the next tier's full cost; GTE spends 1,428.6 ms in
  conversion and bias at 8,192 x 4, against 509.3 ms for Nomic; attention I/O costs 0.41 to 0.77 s at
  the largest cases; each tier is a separate worker with its own staged weights.

## Cold packing from GGUF

Build the CPU-only packer from an x64 MSVC developer shell with
`build_npue_probe.py --packer --output pack-npue.exe`.
`pack_gguf.py WEIGHTS DESIGN OUTPUT --packer EXE --gguf-sha256 HASH` converts
one of the six Q8_0 files to a deployable NPUE container. The input directory
needs only the GGUF, and the tool rebuilds the tokenizer and staged tensors.
The projection design supplies sequence capacity and tile dimensions. GTE
includes its F32 sparse head, and Nomic packs the published dynamic context.

All six cold packs matched the corresponding staged packs in every tensor.
GTE was byte-identical as a container. MiniLM, BGE and Nomic have different
staged safetensors hashes. BGE records the corrected 512-position slice in its
fusion metadata. Nomic keeps the GGUF's layer-norm epsilon metadata, which
the current native runtime implements as 1e-12.

A second cold run reproduced all six file hashes. The tool
refused a mismatched GGUF checksum, a 512-token MiniLM design and a gated
layout for ungated BGE. Raw comparison `.plans/bert/direct-gguf-parity.log`
has SHA-256 `b7ebe567465027be4ce6d691ad9aa8d436d70c184ede5258ccdb5d5b0e5a6da3`.
Raw replay `.plans/bert/direct-gguf-replay.log` has SHA-256
`d7893f5073b26f9e1e0aecce514ea169746be943a67f792438da5e00babe1ac8`.

Phlegm `5c133b9` accepts the GGUF directly in `serve --embed-model` and
`bench embed --embed-model` with `--embed-packer` and
`--embed-gguf-sha256`. Use `--embed-pack-script` to point a development
checkout at the packing script. The Python packaging environment needs
`gguf`, `numpy` and `safetensors`. Packing runs before Phlegm acquires
the device lock. The cache keys on source content, design, packer,
packing scripts and dependency versions. It verifies the GGUF on every
startup and checks the NPUE against its receipt before reuse.

Two concurrent MiniLM cold starts published one cache entry. The warm
lookup reused the same file. The cache rejected a modified NPUE and an
incorrect GGUF checksum. A Phlegm startup test used the actual Q8_0
MiniLM GGUF, then a native test worker opened the pack and returned a
384-dimensional synthetic result. The benchmark reused the pack and
reported the GGUF and NPUE hashes. Device parity and performance on the
GGUF startup route remain open.

The Windows benchmark environment rebuilt MiniLM's 256-token pack in the
same cache used by the queued run. The verified warm lookup returned the
same bytes as the independent cold pack, SHA-256
`82da004f2857af6d0a764b316c119260707f75eb361e1e9f123f90285f3992cd`.
Preflight checked that both projection designs for each encoder use the
same packed weight layout and that the reference checkpoint metadata is
available.

Cache evidence `.plans/bert/cached-gguf-pack.log`, SHA-256
`2dd1a76b18adc918abd7fa7261d1774367d57650e7766294743ad3709d6384ec`.
Startup evidence `.plans/bert/phlegm-gguf-startup.log`, SHA-256
`03f1ba139327fa1733aee1c0540f1c56ad08dcd66489c0bf1febb57aad2b0797`.

## Model features

- GTE dense retrieval passed a short multilingual probe using an English query, related
  German, Spanish, Chinese and Russian passages, and unrelated English and French passages.
  The lowest CPU cosine was 0.999642 across all seven vectors. The gap between the weakest
  relevant passage and the strongest distractor was 0.2652 on NPU and 0.2634 on CPU.
- The resident worker accepts GTE elastic dense widths from 128 through 768
  and normalizes the requested prefix. Replaying its native postprocessing on
  the captured NPU vectors at 512 and 8,192 tokens matched the publisher CPU
  reference at widths 128, 129, 256, 512 and 767. The minimum cosine was
  0.999195. Live HTTP parity remains open.
  [GTE model card](https://huggingface.co/Alibaba-NLP/gte-multilingual-base)
- The stock GTE NPUE pack drops the classifier that the GGUF preserves.
  `extend_npue.py --gte-sparse-head` adds the original F32 weights and bias as
  `sparse.weight` and `sparse.bias`. The 8,192-token pack with SHA-256
  `0d971e06a80b016e4efa67989dec272d564ddfdd0c934d2e4ec9c8967baa7cd3`
  preserves all 150 existing tensors byte for byte. On English and Chinese
  fixtures, applying these tensors to the publisher CPU model's final hidden
  states reproduced `GteForTokenClassification` logits exactly.
- Phlegm accepts `return_sparse: true` for GTE packs carrying the head.
  The worker scores occupied token rows from the resident encoder. Each item
  returns its dense vector and `sparse_embedding` with sorted token-ID indices
  and positive scores. Special IDs are excluded, and repeated token IDs keep
  their highest score. The native scoring replay on publisher CPU hidden states
  matched all positive IDs on English, Chinese and 8,192-token fixtures. The
  maximum absolute score difference was 4.77e-7. Live sparse parity through the
  quantized NPU route remains open.
- Replaying the converted Q8_0 weights on the CPU preserved the positive
  token IDs for the short English and Chinese probes. Sparse cosine was
  0.999995 and 0.999998, with maximum score differences of 0.00704 and
  0.01234. This isolates the effect of quantization before the live NPU
  comparison. Raw report `.plans/bert/gte-q8-sparse-cpu.jsonl`, SHA-256
  `2cd5d9c15392178014f3ae7d7673602460ee47e69407a72f6d207845f7ee24c1`.
- The same CPU comparison at 8,192 tokens preserved all 54 positive token
  IDs. Sparse cosine was 0.999975 and the maximum score difference was
  0.01618. The fixture is the one queued for the live Phlegm sparse check.
  Raw report `.plans/bert/gte-q8-sparse-cpu-8192.json`, SHA-256
  `ab39a4f90b2487d6b7eb711e1f99f8bfd86bfb87b17c335ab8c708da6a529156`.
- Nomic accepted `search_query`, `search_document`, `clustering` and `classification`.
  All four vectors differed for the same text and matched their task-specific CPU references
  with a minimum cosine of 0.998892. Stock OFLM returned 768 values for a request
  with `dimensions: 256`. The resident worker and Phlegm accept 64, 128, 256,
  512 and 768. The reduced-width route centers the full vector before taking and
  normalizing the prefix. [Publisher Matryoshka reference](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5#adjusting-dimensionality)
- A native replay of the postprocessing code on saved NPU vectors matched the
  publisher CPU reference at 2,048 and 8,192 tokens for all four reduced widths.
  The minimum cosine was 0.997466 and all norms were within 1e-6 of 1.
  End-to-end Phlegm validation remains open while the Inkling run holds the
  shared NPU lock. Raw report `.plans/bert/nomic-matryoshka-native.log`, SHA-256
  `e5c0433b2b8694a3605a80b5f0f3c2a0d38f43c7046805c83c7af6444c26d0bc`.
- A CPU replay of the publisher's Nomic Q8_0 GGUF matched the original
  checkpoint using dynamic RoPE at 2,048 and 8,192 tokens. Across dimensions
  64, 128, 256, 512 and 768 the minimum cosines were 0.99840 and 0.99821,
  respectively. The GGUF has all 30,522 tokenizer IDs. The original
  checkpoint has six additional, unassigned vocabulary padding rows.
  Raw report `.plans/bert/nomic-q8-cpu-context-parity.json`, SHA-256
  `13dc285fb34e1bc3f2ce297ef5a84c2e99cfe2a01a86c56c97b2931badba5f00`.

Raw report `.plans/bert/features.log`, SHA-256
`52028291087aa646355099bce62fd0a3053bfa0df835e1f21bd20ce60d224901`.
GTE elastic replay `.plans/bert/gte-elastic-native.log`, SHA-256
`baadf3a3268aac18b105abc485aeda045fcc7b555a6ee79d525bdb759ec180e5`.
Classifier check `.plans/bert/gte-sparse-head-check.log`, SHA-256
`09bea59684021247b3d9d9b82ab788c1db5c394f9488b6d7e0480f15d98e536b`.
Native sparse replay `.plans/bert/gte-sparse-native.log`, SHA-256
`4367ef8b69b4eb553ed7a10831b095fac794cf8ead8d356ce262ea0770494f73`.

## OFLM side

- Make a clean GTE pull reproducible by pinning the known config revision or accepting and
  validating the publisher's updated metadata. Demonstrate a cold pull and pack on the chosen route.
- Keep the declared model lengths, packed position capacity and shipped design coverage aligned.
  Verify `oflm serve`, `oflm-test --embedding`, the benchmark page, the Recommended models table,
  and the requested published-GGUF setup for each tag.
- Teach the embedding test suite to send a supported task prompt for its ordinary Nomic requests.
  Keep its separate task and error-path coverage.
- Map the encoder's over-limit error to an HTTP 400 with the input length and supported limit.
- Route registered embedding entries to NPUE by declared family and design. Keep the actual
  GGUF quant in the registry metadata and report the runtime packing format separately.
- Honor and validate supported embedding dimensions. Expose GTE's sparse output or document
  the dense-only route and its reason.
- Keep the 64-token throughput route and select larger compiled rows for longer inputs.
  Cache compatible sequences in one context where the physical image matches. Measure the
  steady-state dispatch path across length changes before promoting a release default.

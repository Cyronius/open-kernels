# Recommended models: progress to the production bar

The top-tier models from OFLM [#240](https://github.com/Atomic-Germ/OpenFlowLM-Next/issues/240),
and how far each one is toward the production bar in `AGENTS.md`. OFLM owns the list. This file
tracks the kernel and engine side. The registry entry, `oflm add` / `serve`, `oflm bench`, the
benchmark pages and app features (reasoning parse, tool calling) go in separate OFLM PRs and are
listed per model under "OFLM side".

Update this file in the same commit as the evidence. Each model's full audit is a
`## Production bar` table in its spec; a model passes when that table has no open row.

## Status

`done` = measured and recorded; `open` = work left; `n/a` = does not apply, reason in the audit;
`?` = not audited yet.

| Model | Block prefill | Near optimal | Real context | All on NPU | Drafter | Quantized GGUF | Kernel side |
|---|---|---|---|---|---|---|---|
| flux2-klein:4b | n/a | done | n/a | done | n/a | done (Q8_0) | **passes** (Linux GGUF run open) |
| Granite 4.2 3B | done (`attn_fa` to 131,072) | done (decode 1.08x / 1.21x / 1.25x measured floor at 8k / 32k / 129k; long prefill profiled) | done (131,072 real tokens and overflow rejected) | done (host stages named) | done (lookup) | done (IBM Q4_1 GGUF) | **passes on the tested Windows NPU stack** ([audit](specs/open-engine/spec.md), OPEN-FAMILY-GRANITE) |
| Gemma 4 E2B / E4B | done for E4B text (#238); E2B not rerun | open (unprofiled; prefill fell 85 to 62 tok/s) | open (32k once, not repeated) | open (towers refused) | open (Unsloth MTP, prompt lookup) | open (Google QAT Q4_0; Unsloth reason to record) | [planned](specs/open-engine/plans/gemma4e-production-bar.md); vision, video, audio not open |
| BERT embeddings (bge x3, minilm, nomic, gte) | done (MiniLM and the three BGE models in one fused dispatch at all lengths; GTE fused to 2,048 and Nomic to 512, device QKV and GEMM streams above) | done (resident Phlegm routes at batch one: Nomic 246 ms at 2,048, both models 508–532 ms at 4,096 and 1.22–1.27 s at 8,192) | done (MiniLM 256, BGE 512, Nomic and GTE 8,192 through Phlegm) | done (all encoder layers on NPU; host input preparation, rotary tables, binding, synchronization and pooling measured by tier) | n/a (encoder) | done (publisher or community Q8_0 GGUF for all six; owner chose Nomic Q8_0; Q4 rejected at cosine 0.861–0.985) | [passes on the tested Windows NPU stack](specs/open-engine/bert-embeddings-production-bar.md) |
| whisper-v3:turbo | ? | ? | ? | open (decoder on host) | ? | ? | not started |
| qwen3.6-moe:35b-a3b | done (layer-major block route; image prompts too) | done (decode 71.3 ms a step, 1.27x its 56 ms stream floor, on one context; prefill 334 tok/s at 8k: experts at 16 tokens a visit, MoE pipelined, DeltaNet fused, `attn_fa256`) | done (needle at 262,000, also through `phlegm serve` in 36 min; `attn_fa256` 6x at 262k) | done (host stages named; vision tower on the host) | done (MTP head + two-row verify, exact; 1.24-1.40x Strix Point; on Strix Halo's faster one-context decode 1.05x on code, cost-aware fallback elsewhere) | done (Unsloth UD-Q4_K_S, q8 projections kept, the Q6_K head on its own codes) | **passes** ([audit](specs/open-engine/spec.md), OPEN-FAMILY-QWEN36MOE-GGUF); benches are development runs |
| gpt-oss:20b | done (`attn_fa_gx` to 131k) | done, rest named (decode 82-84 ms short; 409 ms a step at 131k, compute-bound over a 170 ms stream floor) | done (needle at 130,500) | done (host stages named) | done (measured rejection: prompt lookup, DFlash) | done (ggml-org MXFP4 GGUF) | **passes** ([audit](specs/open-engine/spec.md), OPEN-FAMILY-GPTOSS); bench is a development run |
| Qwen3-0.6B | GGUF block smoke and equal schedule logits at 4,097 | At 32K grouped NPU decode rose from 3.72 to 7.16 tok/s and took 1.25× the grouped transfer-only time. Vulkan reached 15.46 tok/s in the matched sweep. The rebuilt default validated at 32.07 decode tok/s at 4,096. A tagged same-window run measured 1,013.18 to 1,011.56 prefill and 21.09 to 31.91 decode tok/s | rebuilt grouped default passes CLI and HTTP reasoning and tools, and reproduces all three keys from 32,704 uncached input tokens | prefill host stages and decode overhead measured | four-row lookup matches greedy fixtures, 0.93–1.47× on sliced KV, opt-in | Unsloth Q4_K_S, wider same-GGUF check +0.60% fresh and −0.61% cached PPL | [in development](specs/open-engine/plans/qwen-dense-production-bar.md#production-bar) |
| Qwen3.5-2B | NPU block prefill with exact FFN staging parity | open. Four-row AX cuts the synthetic 32K step by 18.7% and validates at 12.93 Phlegm decode tok/s at 4,096. On the earlier bundle Vulkan decoded 6.48× faster at 32K | corrected bundle recalls three keys from 262,112 input tokens. Four-row replay pending | prefill host stages, decode overhead and host vision measured | MTP opt-in. Four-row verifier rollback and greedy parity pass | Unsloth Q4_K_S. Wider same-GGUF quality holds on the four-row bundle | [in development](specs/open-engine/plans/qwen-dense-production-bar.md#production-bar) |
| Qwen3.5-4B | `kernels-4b-combined` on Linux. NPU block prefill at 300 and 2,100 tokens with bit-identical follow-on logits | combined Linux replay 84.2 → 134.5 ms/step across positions 0 to 32,512 (213 ms at depth on broadcast, 1.23× stream floor). Attention walk remains compute-bound | exact 130,528-token recall on the combined set (634 s). Earlier Linux set recalled all keys at 261,600 tokens (1,790 s) | host prefill and decode costs profiled. Native Linux image tower 183–220 ms | **prompt lookup by default**, with 2- and 4-row verification selected per cycle. Greedy parity on all four prompt pairs, code copy 85 → 59 ms/token, text copy 85 → 42 ms/token. MTP opt-in | Unsloth Q4_K_S. Combined exactness gates pass | combined Linux Strix Halo development build passes run and streamed serve. Phlegm development bench at 512–4,096: 302.43–335.71 prefill / 10.93–11.63 decode tok/s. 32K bridge trial: 290.63 prefill / 7.32 decode tok/s. Linux HTTP rejects stills and ignores video frames. [in development](specs/open-engine/plans/qwen-dense-production-bar.md#linux-update-2026-12-07-the-verify-set-and-the-decode-at-depth-set-combined) |
| Qwen3.5-9B | `kernels-9b-combined` on Linux. NPU block prefill at 300 and 2,100 tokens with bit-identical follow-on logits | combined Linux replay 129.5 → 179.6 ms/step across positions 0 to 32,512 (267 ms at depth on broadcast, 1.20× stream floor). Attention walk remains compute-bound | exact 32,736-token recall on the combined set (192 s). Earlier Linux set recalled all keys at 130,528 and 261,600 tokens (969 and 2,430 s, bridge peaks 28.2 and 36.4 GiB). Mixed KV remains open | host prefill and decode costs profiled. Native Linux image tower 412–417 ms | **prompt lookup by default**, with 2- and 4-row verification selected per cycle. Greedy parity on all four prompt pairs, code copy 131 → 91 ms/token, text copy 131 → 68 ms/token. MTP opt-in | Unsloth Q4_K_S. Combined exactness gates pass | combined Linux Strix Halo development build passes run and streamed serve. Phlegm development bench at 512–4,096: 170.47–183.34 prefill / 7.32–7.63 decode tok/s. 32K bridge trial: 170.57 prefill / 5.53 decode tok/s. Linux HTTP rejects stills and ignores video frames. [in development](specs/open-engine/plans/qwen-dense-production-bar.md#linux-update-2026-12-07-the-verify-set-and-the-decode-at-depth-set-combined) |
| Ternary Bonsai 2 27B | ? | ? | open (8k of 262k) | ? | done (DFlash 2 + lookup) | open (reads PQ2_0 via q4nx-build) | not started; work not on main |

The `open` and `done` cells for models with no audit come from #240's own notes.

## Per model

### flux2-klein:4b

Audit: [flux2-klein-native.md](specs/open-engine/flux2-klein-native.md#production-bar-oflm-agentsmd-240)
(2026-11-14). Kernel side passes: profiled with what is left named, every op on the NPU, Q8_0 GGUF
quality-gated against the reference, t2i and edits at 512 and 1024.

- Open: the GGUF config has not run on Linux.
- OFLM side: the registry entry names the prepacked `Cyronius/FLUX.2-klein-4B-NPU2` bundle and
  states `bfp16`; no `oflm serve` Images API pass; no benchmark page.

### Granite 4.2 3B

Audit: `spec.md` OPEN-FAMILY-GRANITE, "Production bar" (2026-11-19). Plan:
[granite-production-bar.md](specs/open-engine/plans/archive/granite-production-bar.md).

- Done: IBM's Q4_1 GGUF runs directly (multipliers folded at load); `attn_fa` covers every window to 131,072; runs
  complete at 120k and 130k; needle answers match llama.cpp at 32k and 64k, depths 10 / 50 / 90 %, on the default
  route; prompt lookup is SPEC IDENTICAL at 2k / 8k / 32k (1.5-2.3x on copy-heavy replies); Uno rejected as the
  default (q4nx sidecar, at most +0.03x); host stages named.
- Exact context (2026-11-30): the selected bundle accepted 131,072 real tokens with all 40 attention layers
  on the NPU in every request and rejected capacity plus one. Eight real-cache decode steps near the limit
  had a median of 391.45 ms. The audit records the chunk sizes, profile and final logit hash.
- Speed (2026-11-19, `g131072_v4`): prefill 666 / 727 / 428 / 162 tok/s at 512 / 2k / 8k / 32k (was 226 / 248 / 194 /
  103; Vulkan 747 / 680 / 457 / 157); decode 41.7 / 47.2 / 63.3 / 128.2 ms a step at depth 0 / 2k / 8k / 32k (was 41.8 /
  ~50 / 73.2 / 167.1). Needles and prompt lookup unchanged.
- Near-optimal work: the shipped decode step measures 1.08x / 1.21x / 1.25x the transfer and dispatch floor
  at 8,192 / 32,768 / 129,024 synthetic positions. Decode scoring and long-prefill `attn_fa` arithmetic
  account for the remaining device work. At 32k the host work is mainly the fp64 residual and norm tail,
  GEMM tiling and buffer synchronization. The device prep stream handles Q packing, RoPE and KV writes.
- Phlegm (2026-11-30): the IBM Q4_1 GGUF runs through `run` and `serve` with explicit block prefill. The tagged
  `v0.1.0` benchmark validated the eight-way attention bundle at 541 / 740 / 731 / 613 tok/s prefill and
  22.4 / 21.5 / 20.7 / 18.6 tok/s decode for 512 / 1k / 2k / 4k inputs. The candidate matched the shipped logits
  at 32k and on a continuation that fills an 8,192-token context using NPU attention. The audit records both
  benchmark runs and their report hashes.
- Phlegm CLI and HTTP checks passed on the selected bundle with both the tagged and development builds.
  HTTP verified thinking mode and a structured tool-result round trip.
- OFLM side: registry entry (IBM Q4_1 GGUF, q4_1, granite, 131,072); `oflm add` / `serve` / `bench`; benchmark
  page; reasoning block not parsed; tool calling not checked.

### Gemma 4 E2B / E4B

Plan: [gemma4e-production-bar.md](specs/open-engine/plans/gemma4e-production-bar.md) (2026-11-18).
The text work is in OFLM draft #238 and is not in this repo yet. The model is not on #240's list yet.

- Done (E4B, #238): block prefill, KV sharing, per-layer inputs on the NPU, `oflm serve` text.
- Open: import #238; E2B on the NPU; 131,072 context; profile; drafter (Unsloth MTP); the vision
  tower, video and the audio tower on the NPU from the mmproj GGUF.
- OFLM side: registry entries with mmproj and drafter; video request shape; thinking-on answer
  lost to reasoning; tool calling on the open path; benchmark page.

### gpt-oss:20b

Audit: `spec.md` OPEN-FAMILY-GPTOSS, "Production bar: gpt-oss:20b" (2026-11-21). Branch `gptoss-att8`.

- Done: ggml-org's MXFP4 GGUF runs directly; decode is one merged core image (attention and experts, 16 attention cores
  with KV windows, 8-row blocks); prefill attention on the NPU (`attn_fa_gx`: 64 heads, learned sink, runtime window)
  to 131,072 rows; the needle answers at 32k, 65k and 130.5k; YaRN ramp bounds as llama.cpp's; 32 of 32 greedy tokens
  equal llama.cpp's; `phlegm run` / `serve` with reasoning effort and tool calls; host stages named.
- Speed (`phlegm bench --development`, 2026-11-21): prefill 224 / 276 / 295 / 296 tok/s and decode 11.7 / 11.4 / 11.1 /
  10.7 tok/s at 512 / 1k / 2k / 4k. Prefill 177 s at 32k, 1882 s at 130.5k; decode 457 ms a token at 130.5k.
- Drafter: rejected with measurements. A rows pass costs 1.6 decode steps for 2 tokens (expert unions); DFlash accepts
  2.67 tokens a cycle offline. EAGLE3 not tried.
- Open (optional): decode attention at depth (`ATTN_G5` cuts the step 28 % but gives wrong logits at this shape); a tagged phlegm release
  for a publishable bench report.
- OFLM side: registry entry (MXFP4 GGUF, gptoss, 131,072); `oflm add` / `serve` / `bench`; benchmark page; README row.

### BERT embeddings

Audit: [bert-embeddings-production-bar.md](specs/open-engine/bert-embeddings-production-bar.md), sections
"2026-11-28 hardware results", "Production routes and context sweep", "Fused int8 encoder for MiniLM
and the three BGE models (2026-11-29)", "Fused encoder for Nomic and GTE to 512 tokens (2026-11-29)" and
"Slot graphs for 1,024 and 2,048 tokens".

- Done: all six serve their Q8_0 GGUF through `phlegm serve` / `phlegm bench embed` and match the publisher
  CPU model (worst cosine 0.9964 Nomic, 0.9994-0.9998 the others) with HTTP 400 at the limit plus one;
  Nomic dynamic RoPE and Matryoshka widths at 8,192; GTE sparse output at 8,192; length tiers in Phlegm.
- Speed (Strix Point, Windows, Balanced, Arbiter `--measure`, 2026-11-28): faster than four-thread FP32 CPU
  in every measured case except inputs that pad to a much larger tier. At the limit, batch one:
  MiniLM 12.4 ms (2.9x CPU), BGE-small 73.8 ms (2.0x), BGE-base 107.4 ms (4.4x), BGE-large 329 ms (5.2x),
  Nomic 1.55 s at 8,192 (14.3x), GTE 1.76 s (12.5x).
- Fused encoder (2026-11-29, `open_kernels/designs/bert_fused`, requirement `OPEN-BERT-FUSED`): MiniLM and
  the three BGE models run every layer in one NPU dispatch at all their lengths. Through
  `phlegm bench embed` on a quiet machine, GEMM route to fused route at the limit, batch one: MiniLM 10.5
  to 1.7 ms, BGE-small 47.0 to 12.8 ms, BGE-base 68.2 to 39.1 ms, BGE-large 295 to 107 ms; at 128 x 1:
  BGE-base 38.2 to 8.6 ms, BGE-large 289 to 20.8 ms. Cosine to the publisher model through Phlegm: MiniLM
  0.99910, BGE-small 0.99966, BGE-base 0.99947, BGE-large 0.99955.
- Nomic and GTE on the fused encoder to 512 tokens (2026-11-29): rotary positions and the gated FFN run
  on the cores; prompts, reduced dimensions and GTE sparse output work on the route. GEMM route to fused
  tiers through `phlegm bench embed`: Nomic 116 to 10.5 ms at 128 x 1 and 120 to 49.8 ms at 512 x 1; GTE
  136 to 10.6 ms and 142 to 50.5 ms. Cosine through Phlegm on all tiers: Nomic 0.99641 worst from
  the Q8_0 GGUF and 0.99740 from the publisher F16 GGUF, GTE 0.99906.
- Slot graphs for 1,024 and 2,048 tokens (2026-11-29): GTE runs on the fused encoder to 2,048 tokens
  (376 to 115 ms at 1,024 x 1, 405 to 307 ms at 2,048 x 1, cosine 0.99889 worst through Phlegm).
  Nomic's fused tiers stop at 512 tokens: the owner chose its Q8_0 GGUF (2026-11-29), and its int8 rows
  lose cosine with length (0.99497 at 1,024 tokens).
- Tier table and route decisions: audit section "Owner decisions and the tier table". Nomic's 2,048 tier
  runs on the one-context ELF route (361 to 264 ms at 2,048 x 1). The owner confirmed two contexts for
  Nomic and GTE at 8,192 tokens on 2026-11-30, avoiding about 26 s of startup and warm-up at a steady-state
  latency cost of about 2%.
- Compact fused packs (2026-11-30): the worker reads the GGUF's Q8_0 word blocks at lookup. All six
  matched their FP32-table worker responses. GTE's fused pack fell from 925 MB to 361 MB.
- At 8,192 tokens, Phlegm's bracketed median latency fell about 16% for GTE and 3% for Nomic
  with the paired NPU FFN gate. Both exports passed publisher quality and the full-context serving check.
- An experimental ELF route runs all LayerNorm and residual stages on the NPU. It passed publisher
  quality and Phlegm serving checks on all three long tiers. At 8,192 tokens, Nomic's median
  latency fell about 4% at batches one and four against the NPU FFN gate route. GTE at 8,192
  tokens and Nomic at 2,048 still need stable comparisons.
- An experimental QKV route keeps projection, rotary transforms and attention tensors on the NPU.
  The device buffer handoff passed publisher quality checks in both context configurations.
  Phlegm served all three long tiers from Q8_0 GGUF. At 8,192 tokens, latency fell about 18%
  for GTE and 16–17% for Nomic compared with LayerNorm alone. At 2,048 tokens Nomic's latency
  fell 15% at batch one and 21% at batch four. The dedicated 4,096 tier cut both models'
  latency about 58% on 4,096-token inputs. The full routed sweeps completed, along with
  42 direct and Phlegm worker lifetimes in restart tests. The audit records the earlier Windows NPU
  lost-command incident.
- OFLM side: registry entries (Q8_0 GGUF, real context), `oflm add` / `serve` / `bench`, benchmark page,
  README row, HTTP 400 at the limit, Nomic task prompt in `oflm-test`.

### qwen3.6-moe:35b-a3b

Audit: `spec.md` OPEN-FAMILY-QWEN36MOE-GGUF, "Production bar: qwen3.6-moe:35b-a3b" (2026-11-24, updated 2026-11-27, closed 2026-11-28).
Plans: [qwen36moe-production-bar.md](specs/open-engine/plans/qwen36moe-production-bar.md),
[qwen36moe-attn-fa256.md](specs/open-engine/plans/qwen36moe-attn-fa256.md), handoff
[qwen36moe-handoff.md](specs/open-engine/plans/qwen36moe-handoff.md).

- Done: Unsloth's UD-Q4_K_S GGUF runs directly (Q4_K experts exact, Q8_0 projections at q8, the q8 shared expert on
  the host in decode), KL 0.0235 against llama.cpp Vulkan (Strix Point; backend spread 0.019) and 0.0278 against
  llama.cpp CPU (Strix Halo, another text); layer-major block prefill; needles at 4k, 8k, 32k, 131k and 262,000;
  `attn_fa256` (the full layers' block attention in one NPU dispatch: 262k prefill 6x); the MTP drafter on a
  two-row verify pass (`phlegm serve --speculative mtp` 1.24-1.40x on Strix Point, 1.06-1.18x on Strix Halo, output identical to `off`); vision (the mmproj
  tower on the host, image prompts on the block route, `phlegm serve` image parts, the test image answered word for
  word as llama.cpp answers it); `phlegm run` / `serve` with reasoning and a tool call; host stages named; lost
  routed dispatches recovered on a new hardware context (OPEN-ROUTE-REDO). Runs on Linux (Strix Halo) and Windows.
- Speed (Strix Point, Windows, performance mode, `phlegm bench --development`, 2026-11-24): prefill 156 / 180 / 188 /
  188 tok/s and decode 9.1 / 8.9 / 8.6 / 8.1 tok/s at 512 / 1k / 2k / 4k; with `attn_fa256` 4k 218 tok/s, 32k 193,
  262k 107 (CLI). Strix Halo (Linux, Default power mode, an `arbiter --measure` unit, 2026-11-27, one-context images, early
  up|gate fills, the Q6_K head): prefill 223 / 277 / 313 / 332 tok/s and decode 13.5 / 13.1 / 12.5 / 11.4 tok/s at
  512 / 1k / 2k / 4k.
- Left, named in the audit: decode at 1.27x its 56 ms stream floor (the streams at 38-43 GB/s against 52, the routed
  experts' hidden round trip); the DeltaNet conv and delta rule and the vision tower on the host; the token-batched
  expert kernel core-bound at 8 tokens a visit; `attn_fa256` at 2.3x its transfer floor; the verify pass at 1.67
  plain steps, which leaves MTP near break-even on Strix Halo.
- Closed 2026-11-28: the bar is met. Next on this model, in order: a verify pass of three or four rows near the
  price of two (the drafter's payoff on Strix Halo), then a long-context profile on the shipped set (the 131k /
  262k numbers predate it; at 131k the host stages were over half of prefill).
- OFLM side: registry entry (Unsloth MTP GGUF, `UD-Q4_K_S`, qwen35moe, 262,144, mmproj and MTP drafter); `oflm add` /
  `serve` / `bench`; benchmark page; README row.

### Others

Not audited. Local evidence to start from:

- whisper-v3:turbo: no spec here; FLM rows in
  [flm-kernel-matrix.md](specs/open-engine/flm-kernel-matrix.md).
- Ternary Bonsai 2 27B: OPEN-QUANT-T2, OPEN-CONVERT-PRISM-TERNARY;
  [bonsai2-dflash2.md](specs/open-engine/plans/archive/bonsai2-dflash2.md).

## Honorable mention

Other models we support and test, but do not recommend (#240 discussion). They are not top tier,
so the bar does not gate them.

| Model | Reason | Local evidence |
|---|---|---|
| Qwen3.8-27B | Removed from #240: decode about 2.2 tok/s on the open engine | [qwen38-main-rebaseline.md](specs/open-engine/plans/qwen38-main-rebaseline.md), [qwen35-27b-bringup.md](specs/open-engine/plans/qwen35-27b-bringup.md) |

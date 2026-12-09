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
| Gemma 4 E2B / E4B | done (256-token blocks; host attention to 4,096, `fa_wide` past it) | open (decode at a short prompt 1.18x / 1.40x the stream floor: E4B 60 ms against 50.7, E2B 35 ms against 25.0, Q4_0-native pools; at 32K E4B 135 ms (1.95x) and E2B 77 ms (2.26x) with per-core KV slices and the G5 scorer on bf16 q and p on the global layers, which were 3.5x / 5.2x before; the window walk is now bound by its one stream a kind, about 12 GB/s; with the 8-bit global cache (`open_kernels_q40bfp`, `G4E_KVBFP=1`) E4B 102 ms (1.48x) and E2B 60 ms (1.76x) at 32K; with the head on the layer image (`open_kernels_q40bfp2`, `G4E_HEAD=1`, Q4_0 head) E2B 56.4 ms (1.65x) at 32K; recommended sets: E2B `open_kernels_q40bfp2`, E4B `open_kernels_q40bfp` (q4_1 head; the Q4_0 head costs E4B 0.9 % perplexity, owner decision 2026-12-07); 2K/8K E4B 71/77 and E2B 42/45, 32K prefill back on `fa_wide` through a bf16 copy kept for the prompt) | E4B and E2B recall exact at the model's full context: three keys from 130,528 prompt tokens through `phlegm serve` (E4B 924 s, E2B 648 s, bf16-cache sets; E2B again on its shipping set `open_kernels_q40bfp2`, 131,040 tokens, 615 s, bridge peak 9.3 GB); 32K needle exact (360 s) | done for text (embedding lookups and short-prompt attention on the host); towers left out | lookup opt-in: output identical, slower without an L-row pass (scoped: a `gx.py` rows image is days of work) | Google QAT Q4_0 (Unsloth KL not measured) | [in development on Linux](specs/open-engine/plans/gemma4e-production-bar.md#production-bar-2026-12-06-linux-strix-halo-development-build) (on main since `68b0935`; merged-main development bench, E2B on `open_kernels_q40bfp2`, single run: 301.60–339.82 prefill / 24.78–26.40 decode tok/s at 512–4,096); vision, video, audio left out |
| BERT embeddings (bge x3, minilm, nomic, gte) | done (MiniLM and the three BGE models in one fused dispatch at all lengths; GTE fused to 2,048 and Nomic to 512, device QKV and GEMM streams above) | done (resident Phlegm routes at batch one: Nomic 246 ms at 2,048, both models 508–532 ms at 4,096 and 1.22–1.27 s at 8,192) | done (MiniLM 256, BGE 512, Nomic and GTE 8,192 through Phlegm) | done (all encoder layers on NPU; host input preparation, rotary tables, binding, synchronization and pooling measured by tier) | n/a (encoder) | done (publisher or community Q8_0 GGUF for all six; owner chose Nomic Q8_0; Q4 rejected at cosine 0.861–0.985) | [passes on the tested Windows NPU stack](specs/open-engine/bert-embeddings-production-bar.md) |
| whisper-v3:turbo | done (30 s block encoder) | open (the resident retry-score package took 4.64–4.69 s versus 15.80–16.05 s for same-weight 16-thread whisper.cpp on the shared machine. The preceding exact-GELU package matched all 146 clips. The four-slot FFN candidate ran 9.4% faster in isolation and 1.2% faster through the Phlegm worker by paired medians. Its matched transfer control took 3.18 ms against 4.58 ms active in that window. The candidate matched all 146 qualification clips and a forced retry. The long CLI bracket did not show a consistent win, so paired K remains opt-in. The 64-row decoder took 3.06 ms at full context versus 2.37 ms for matched transfers. Packed QKV took 3.16 ms versus 2.98 ms and encoder attention took 2.38 ms versus 1.64 ms. Compare CPU brackets in the audit) | 123 s of distinct speech through Phlegm; combined replay through all 448 decoder positions | verified for the resident package (guarded greedy and sampled routes run PCM-to-log-mel, the encoder, cross-K/V packing, decoder arithmetic, token selection and word alignment on the NPU. Device capture passed all 448 positions and the Phlegm word-timing checks. The package starts without a software decoder. The sampled selector generates random draws on the NPU from a request seed. The adaptive policy gathers token pieces and selected scores from device buffers. Sampled self-attention reads geometry from the position table. The selector retains timestamp history and advances the draw counter on the NPU. The device selects sampled continuation embedding slabs. An opt-in two-step continuation path preserves the word-timing corpus and saves 182 launches on a 123 s recording. The host binds forced and initial inputs, seeds attempts, and schedules dispatches and retries.) | done (measured rejection of prompt lookup) | done (published Q4_K_M selected after English and noisy multilingual checks against Q8_0) | [draft audit](specs/open-engine/whisper-v3-turbo.md) |
| qwen3.6-moe:35b-a3b | done (layer-major block route; image prompts too) | done (decode 71.3 ms a step, 1.27x its 56 ms stream floor, on one context; prefill 334 tok/s at 8k: experts at 16 tokens a visit, MoE pipelined, DeltaNet fused, `attn_fa256`) | done (needle at 262,000, also through `phlegm serve` in 36 min; `attn_fa256` 6x at 262k) | done (host stages named; vision tower on the host) | done (MTP head + two-row verify, exact; 1.24-1.40x Strix Point; on Strix Halo's faster one-context decode 1.05x on code, cost-aware fallback elsewhere) | done (Unsloth UD-Q4_K_S, q8 projections kept, the Q6_K head on its own codes) | **passes** ([audit](specs/open-engine/spec.md), OPEN-FAMILY-QWEN36MOE-GGUF); benches are development runs |
| gpt-oss:20b | done (`attn_fa_gx` to 131k) | done, rest named (decode 82-84 ms short; 409 ms a step at 131k, compute-bound over a 170 ms stream floor) | done (needle at 130,500) | done (host stages named) | done (measured rejection: prompt lookup, DFlash) | done (ggml-org MXFP4 GGUF) | **passes** ([audit](specs/open-engine/spec.md), OPEN-FAMILY-GPTOSS); bench is a development run |
| Qwen3-0.6B | GGUF block smoke and equal schedule logits at 4,097 | At 32K grouped NPU decode rose from 3.72 to 7.16 tok/s and took 1.25× the grouped transfer-only time. Vulkan reached 15.46 tok/s in the matched sweep. The rebuilt default validated at 32.07 decode tok/s at 4,096. A tagged same-window run measured 1,013.18 to 1,011.56 prefill and 21.09 to 31.91 decode tok/s | rebuilt grouped default passes CLI and HTTP reasoning and tools, and reproduces all three keys from 32,704 uncached input tokens | prefill host stages and decode overhead measured | four-row lookup matches greedy fixtures, 0.93–1.47× on sliced KV, opt-in | Unsloth Q4_K_S, wider same-GGUF check +0.60% fresh and −0.61% cached PPL | [in development](specs/open-engine/plans/qwen-dense-production-bar.md#production-bar) |
| Qwen3.5-2B | NPU block prefill with exact FFN staging parity | open. Four-row AX cuts the synthetic 32K step by 18.7% and validates at 12.93 Phlegm decode tok/s at 4,096. On the earlier bundle Vulkan decoded 6.48× faster at 32K | corrected bundle recalls three keys from 262,112 input tokens. Four-row replay pending | prefill host stages, decode overhead and host vision measured | MTP opt-in. Four-row verifier rollback and greedy parity pass | Unsloth Q4_K_S. Wider same-GGUF quality holds on the four-row bundle | [in development](specs/open-engine/plans/qwen-dense-production-bar.md#production-bar) |
| Qwen3.5-4B | `kernels-4b-combined` on Linux. NPU block prefill at 300 and 2,100 tokens with bit-identical follow-on logits | combined Linux replay 84.2 → 134.5 ms/step across positions 0 to 32,512 (213 ms at depth on broadcast, 1.23× stream floor). Attention walk remains compute-bound | exact 130,528-token recall on the combined set (634 s). Earlier Linux set recalled all keys at 261,600 tokens (1,790 s) | host prefill and decode costs profiled. Native Linux image tower 183–220 ms | **prompt lookup by default**, with 2- and 4-row verification selected per cycle. Greedy parity on all four prompt pairs, code copy 85 → 59 ms/token, text copy 85 → 42 ms/token. MTP opt-in | Unsloth Q4_K_S. Combined exactness gates pass | combined Linux Strix Halo development build passes run and streamed serve. Phlegm development bench at 512–4,096: 302.43–335.71 prefill / 10.93–11.63 decode tok/s. 32K bridge trial: 290.63 prefill / 7.32 decode tok/s. Linux HTTP rejects stills and ignores video frames. Merged main (open-kernels `70dfbef`, Phlegm `df699a8`), development bench single run: 302.67–336.54 prefill / 10.57–11.36 decode tok/s. [in development](specs/open-engine/plans/qwen-dense-production-bar.md#linux-update-2026-12-07-the-verify-set-and-the-decode-at-depth-set-combined) |
| Qwen3.5-9B | `kernels-9b-combined` on Linux. NPU block prefill at 300 and 2,100 tokens with bit-identical follow-on logits | combined Linux replay 129.5 → 179.6 ms/step across positions 0 to 32,512 (267 ms at depth on broadcast, 1.20× stream floor). Attention walk remains compute-bound | exact 32,736-token recall on the combined set (192 s). Earlier Linux set recalled all keys at 130,528 and 261,600 tokens (969 and 2,430 s, bridge peaks 28.2 and 36.4 GiB). Mixed KV remains open | host prefill and decode costs profiled. Native Linux image tower 412–417 ms | **prompt lookup by default**, with 2- and 4-row verification selected per cycle. Greedy parity on all four prompt pairs, code copy 131 → 91 ms/token, text copy 131 → 68 ms/token. MTP opt-in | Unsloth Q4_K_S. Combined exactness gates pass | combined Linux Strix Halo development build passes run and streamed serve. Phlegm development bench at 512–4,096: 170.47–183.34 prefill / 7.32–7.63 decode tok/s. 32K bridge trial: 170.57 prefill / 5.53 decode tok/s. Linux HTTP rejects stills and ignores video frames. [in development](specs/open-engine/plans/qwen-dense-production-bar.md#linux-update-2026-12-07-the-verify-set-and-the-decode-at-depth-set-combined) |
| Inkling 2 Mini | done (256-token blocks; 131K recall on Linux) | open (Artlite reports 472 tok/s prefill and 11.5 tok/s decode at 1K on Strix Halo. The retained Linux policy reached 438.9–441.6 tok/s prefill and 11.04–11.05 tok/s decode at 1K (`dev-22` and the `dev-24` control), 93–94% and about 96% of Artlite. The `dev-22` 512–4,096 sweep reached 350.5–488.9 tok/s prefill and 10.62–11.37 tok/s decode on K4/V4 with 16 host threads. The prefill ELF route still needs a guard against another process using the NPU) | done (bar limit 262,144, set 2026-11-28: 32K, 131K and 262K exact on Linux; the model's stated 1,048,576 is not a bar target) | done (host stages named) | done (DSpark opt-in: bit-equal, -8% to +17%; lookup slower; measured reason) | done (ggml-org IQ4_NL + Q8_0; Unsloth needs NVFP4 kernels) | [in development](specs/open-engine/plans/inkling2-mini-production-bar.md), outside #240 |
| Ternary Bonsai 2 27B | done (t2 block route, layer-major, `attn_fa256` to 262,144: 185-205 tok/s at 512-4,096 in `phlegm bench`, 162 tok/s at 32K; greedy equal to step prefill at 300, 2,100 tokens) | partly (decode 1.11x its stream floor at short context, 1.17x at 8K, 1.33x at 32K: the `ax` window in two kv-slice streams, then 12 attention cores of 2 heads with the G5 scorer and bf16 q / p (`kernels-dec12`, verify too in `kernels-dec12v`; 420 -> 291 -> 227 ms at 32K). A null-compute probe puts the walk within 2 % of its two streams' rate, so what is left at 32K (~42 ms a token) needs more window streams (fills are 16 of 16) or an 8-bit / bfp16 KV cache) | done (recall shown on 2.5, same kernels: 32K, 131K, 262K exact) | partly (attention all on the NPU; DeltaNet alpha / beta moved into the block GEMM as ternary planes (`kernels-long3`, 32K prefill 201 -> 188 s); the DeltaNet conv (7.3 s) and delta rule (12.3 s) still run on the host at 32K; a chunked NPU form is designed and checked in numpy, not built) | done (ternary DFlash 2 drafter through the verify image: 1.71x code / 1.16x chat in Phlegm, identical output; lookup measured slower). The verify image has decode's 12-core kv-slice layout (`kernels-dec12v`, verify rows bit-identical): `phlegm serve` copy task 1.63x at 2K, 1.43x at 8K, 0.97x at 32K (was 0.78x). DFlash 2 stays on at every depth by user decision; a multi-query verify kernel is the lever for 32K | done (PrismML PQ2_0 GGUF loaded directly, q4nx retired, 2026-12-06) | in development: `phlegm run` / `serve` / `bench --development` on the block route; merged main (open-kernels `70dfbef`, Phlegm `df699a8`, `kernels-dec12v`), single run: 192.86–216.53 prefill / 6.27–6.66 decode tok/s at 512–4,096 ([plan](specs/open-engine/plans/bonsai-gguf.md)) |
| Ternary Bonsai 2.5 27B | done (Bonsai 2's kernel set, `attn_fa256`: 185-199 tok/s at 512-4,096) | partly (as Bonsai 2: 1.11x short, 1.33x at 32K on `kernels-dec12v`) | done (three keys exact through `phlegm serve` at 32,736 / 130,528 / 261,600 tokens: 205 / 1,387 / 4,322 s) | partly (as Bonsai 2) | done (Bonsai 2's ternary DFlash 2 drafter, no retraining: 1.92x code / 1.20x chat CLI, 1.71x / 1.16x Phlegm; output identical to speculation off on `kernels-dec12v`, 32K recall exact with speculation auto; on at every depth (0.97x at 32K on Bonsai 2); its own MTP head unused) | done (PrismML PQ2_0-mtp GGUF; same signs and kernels as Bonsai 2) | in development: coherent; `phlegm run` / `serve` (reasoning, tools) / `bench --development` ([plan](specs/open-engine/plans/bonsai-gguf.md)) |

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
Kernel-side production-bar work merged in [open-kernels #4](https://github.com/Cyronius/open-kernels/pull/4).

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
The text work from OFLM draft #238 is imported on branch `gemma4e-production-bar`. The model is not on #240's list yet.

- 2026-12-06 (Linux Strix Halo, development build): #238's text imported onto main (branch
  `gemma4e-production-bar`). E4B and E2B match llama.cpp CPU on 32 of 32 greedy ids; `phlegm run` and
  `phlegm serve` pass plain, reasoning, tool call and tool result. `phlegm bench --development` (single run):
  E4B 100-109 tok/s prefill, 7.7-8.8 tok/s decode; E2B 161-185 and 11.2-16.3 at 512-4,096 tokens.
  Prompt lookup is opt-in: identical to plain decode but slower, because the set has no L-row verify
  pass, and a `gx.py` rows image is days of work. Audit:
  [production bar](specs/open-engine/plans/gemma4e-production-bar.md#production-bar-2026-12-06-linux-strix-halo-development-build).
- Done (E4B, #238): block prefill, KV sharing, per-layer inputs on the NPU, `oflm serve` text.
- 2026-12-07 (branch `gemma4e-kvbfp-impl`): 8-bit global KV records with the bfp16 block scorer. Decode at 32K
  E4B 135 -> 102 ms, E2B 77 -> 60 ms; the 32K needle passes through `phlegm serve` on E2B and E4B; greedy ids
  diverge from the bf16 cache only at near ties. Prefill past 4,096 runs `fa_wide` over a bf16 copy kept for the
  prompt (E2B 32K 285 -> 128 s); perplexity within 0.4 % of the bf16 cache; 131K needle exact on E4B (959 s).
  [Results](specs/open-engine/plans/gemma4e-production-bar.md#results-2026-12-07-open_kernels_q40bfp-against-open_kernels_q40kv2).
- 2026-12-07 (branch `gemma4e-e2b-58`): the final norm and the head as a stream of the layer image
  (`G4E_HEAD=1`, `open_kernels_q40bfp2`), Q4_0 head requantized from Q6_K. Decode at 32K E2B 60.0 -> 56.4 ms
  (1.65x the floor, under the 1.7x goal), E4B 102 -> 98.4 ms (1.42x); short prompts E2B 34.5 -> 30.9, E4B 62 -> 57.
  Perplexity at 8K +0.25 % (E2B) and +0.9 % (E4B) against the q4_1 head; E2B 32K needle exact (128 s).
  Ships on E2B only (owner decision 2026-12-07); E4B keeps `open_kernels_q40bfp` and its q4_1 head.
  [Results](specs/open-engine/plans/gemma4e-production-bar.md#final-norm-and-head-on-the-layer-image-2026-12-07-branch-gemma4e-e2b-58).
- 2026-12-07 (main `70dfbef`, Phlegm `df699a8`, Linux Strix Halo): merged onto main. `phlegm bench --development`
  (single run) on E2B `open_kernels_q40bfp2`: prefill 339.82 / 333.10 / 317.50 / 301.60 tok/s and decode
  26.40 / 26.04 / 25.60 / 24.78 tok/s at 512 / 1,024 / 2,048 / 4,096 tokens (was 161-185 and 11.2-16.3 on 2026-12-06).
- Open: profile the layer image; NPU attention below 4,096; an L-row pass or MTP drafter; the vision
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
### Inkling 2 Mini

- Linux on Strix Halo (2026-11-26): the overlap route and a GCC contraction fix made verify bit-equal to decode
  (partial accept 30 of 30, short greedy parity 64 of 64). Resident decode K/V and singleton-row verify cut the K/V
  stage from ~30 to ~13 ms and a 4-row verify from ~1,050 to ~520 ms. `phlegm serve` passed tools, images, streamed
  reasoning and 32K / 131K recall. Decode is at the NPU's weight-DMA rate (21 GB/s in power mode `default`).
  [Linux section](specs/open-engine/plans/inkling2-mini-production-bar.md#linux-on-strix-halo-2026-11-26).
- 2026-11-27 (Linux): 262K recall exact (256,016 prompt tokens, 9,535 s). A quantized K/V cache (`--kv-format`
  q8, k4v8, k8v4 or k4v4; int8 or nibble codes with a BF16 scale per 32 dims) passes partial accept 30 of 30 in each
  width; mean KL at 16K is 0.0025 for 8/8, 0.0051 for 4/8 and 0.016-0.018 with V at 4 bits. Decode at a padded 262K
  context: 1,234 ms a token with BF16, 845 with 8/8, 774 with 4/4 (NOISY). Prefill experts and dense projections can
  keep int32 sums (`--prefill-int-sums`) and IQ4_NL decodes two codes a lookup: +8% prefill at 1,536 tokens.
  A static tier for keys past the relative extent (no bias bytes, 256 or 512 chunks a launch) takes 4/4 decode at
  the padded 262K context to 545 ms a token, 2.5x faster than BF16 (NOISY); partial accept across the static
  boundary is exact.
  The export default is now K4/V4 with the static tier and int32 sums (speed first); on that bundle the
  `phlegm serve` smoke is 9 of 9 and the 32K recall is exact.
  Prefill calls can be longer than the 256-row attention block (Phlegm sends 2,048 tokens): 93 to 133 tok/s at
  8K on an idle machine with the same kernels, 32K recall exact in 321 s. The dense prefill projections run on
  `gemm_bfp16` (`--prefill-dense-bfp16`, on by default).
  The grouped prefill experts run the bfp16 multiply over 64-row slots (`--prefill-expert-bfp16`, on by default):
  97 to 132 tok/s at 8K under the same load, mean KL against llama.cpp 0.0016 over 256 positions, partial accept
  30 of 30, 32K recall exact.
  [Section](specs/open-engine/plans/inkling2-mini-production-bar.md#quantized-kv-cache-and-prefill-arithmetic-2026-11-27).
- 2026-11-28 (Linux), toward the goal of 80% of Artlite's reported rates (decode 109 ms a token, prefill 378-462
  tok/s): near attention's QK and PV on the bfp16 multiply (a launch 7.2 to 4.6 ms); the host stages vectorized and
  threaded, block copies removed, the block controllers on the host (faster than the device ones), the next host
  stages' weights read while a launch is on the device; the output projection on six columns; a screening head
  (a 4-bit plane of the Q8 head on the NPU, the 1,024 largest logits from the GGUF rows in FP32). KL against
  llama.cpp 0.0015 (BF16 K/V) and partial accept 30 of 30 after the round. Figures and what is left:
  [speed program](specs/open-engine/plans/inkling2-mini-production-bar.md#speed-program-within-20-of-artlite-goal-set-2026-11-27-evening).
- 2026-11-28 (Linux), later: 96-row expert slots with a cheaper on-core weight conversion; host work packed and
  finished behind the dense, attention and expert launches; a sampled host profile, which found a one-thread
  projection and the clearing of chunk arrays; the experts' weight planes packed on the threads. Prefill at 8K
  with a GPU job running: 232 tok/s against 183 before the step (bit-equal), 40 s against 65 s for the first 8K of
  a process. Development sweep on the quiet machine, 16 host threads: 197 / 275 / 336 / 370 tok/s prefill at
  512 / 1,024 / 2,048 / 4,096 tokens, 7.8-8.0 tok/s decode (158 / 221 / 267 / 285 and 5.7-5.9 with a GPU job
  running); the goal is 378 at 1K and 9.2. The earlier comparisons of the program ran with six host threads, not
  16.
  [Sampling and overlap](specs/open-engine/plans/inkling2-mini-production-bar.md#speed-program-the-hosts-time-measured-by-sampling-and-host-work-behind-the-launches-2026-11-28).
- 2026-11-28 (Linux), kernels: the prefill expert stream converts in stages and takes two weight frames a pass
  (a launch pair about 2.0 to about 1.3 ms, the same bits), and the decode image reads IQ4_NL codes two a lookup.
  With a GPU job running: prefill at 8K 233 to 249 tok/s, decode 171 to 162 ms a token. Development sweep on the
  quiet machine afterwards: 240 / 333 / 399 / 436 tok/s prefill at 512 / 1,024 / 2,048 / 4,096 tokens and 8.8-9.2
  tok/s decode (the goal: 378 at 1K and 9.2).
  [Compiler report](specs/open-engine/plans/inkling2-mini-production-bar.md#speed-program-the-compilers-report-on-the-expert-and-decode-kernels-2026-11-28).
- 2026-11-29 (Linux), toward exceeding Artlite's reported rates at 1K: two prefill launches in flight in the ELF
  context; a decode row's attention and its output projection in one launch, with the gating on the head cores
  (48 fewer launches a token); the attention gate and the last four layers' experts as IQ4_NL, requantized at load;
  a decode row's bias in the query records; the host's threads bound, and awake for the launches, while the machine
  is quiet. Two of these give up exactness, under the user's allowance of a little more error for speed: a decode
  row is no longer the bits of its verify row (`INKLING2_TEST_NO_MERGED_ATTENTION=1` restores that), and the IQ4_NL
  gate takes the decode rows' KL against llama.cpp F16 from 0.0112 to 0.0120 (`INKLING2_TEST_Q8_GATE=1`). Partial
  accept 30 of 30 with the merge off; serve smoke 9 of 9.
  [Past Artlite](specs/open-engine/plans/inkling2-mini-production-bar.md#speed-program-past-artlite-goal-set-2026-11-29).
- 2026-11-28: the production-bar context limit for this model is 262,144 tokens (exact recall at 256,016 prompt
  tokens on Linux). The 1,048,576 the model states is not a bar target, and the 1M run named in the entries below is
  no longer planned.
- IQ4_NL and Q8_0 experts run on the NPU during block prefill and decode, alongside the Q8 logits head.
  The version-4 five-token block followed by NPU decode matched 64 llama.cpp greedy IDs on the Ryzen AI 9 HX PRO 370.
  Sharing the expert layout cut measured bridge NPU memory from 32.70 to 15.54 GiB at short context.
  `phlegm run` and plain and streamed `phlegm serve` passed text smoke tests.
  [Production audit](specs/open-engine/plans/inkling2-mini-production-bar.md#production-bar).
- On the 48 sampled ARC prompts, Phlegm NPU IQ4_NL and all three llama.cpp CPU quants matched
  every answer choice from the BF16 CPU reference. All routes scored 44/48.
  [Quant comparison](specs/open-engine/plans/inkling2-mini-production-bar.md#candidate-quant-comparison).
- The optional relative-position attention route passed the isolated million-key test and phlegm text smoke.
  Sharing attention and expert contexts cut short warm decode from 11.06 to 7.43 s over 16 steps.
  The earlier bundle differs from llama.cpp at greedy token 59 on that prompt.
- Optional grouped expert prefill reduced the recorded 1,024-token phlegm prefill from 227.22 to 187.27 s
  with bit-identical boundary logits. The 128-token ranking flipped when the bundle order was reversed.
- Version 8 adds split-scale Q8 attention projections for block prefill. It ran the 1,024-token prefix
  in 78.71 s, halved the paired warm 128-token time and matched all 64 llama.cpp short greedy IDs.
- The fused Q8_0 host projections preserved the CPU target's logits and cut its nine-token decode time
  by about 24% in both test orders. With the new batch path, warm Phlegm decode for eight steps fell
  from 4.76–5.30 s to 2.48–2.75 s with the same greedy IDs in both orders.
- In the ordered 512-token comparison, the v11 development bridge took 6.66–7.97× Vulkan's prefill
  time and 3.83–6.24× its decode time. The fixed trajectory matched 32 of 33 greedy predictions.
  A subsequent NPU logit capture matched all 33 llama.cpp CPU predictions. Tiled host F32
  projections cut warm prefill by 6.0–8.1% in a newer 512-token profile with identical logits.
- The integrated launch-overlap route cut warm 512-token prefill from 23.17 to 14.11 seconds in
  both test orders. One matched 8,225-token pair fell from 510.19 to 295.96 seconds. Both
  comparisons preserved the final logits bit for bit.
  [Prefill evidence](specs/open-engine/plans/inkling2-mini-production-bar.md#host-projections).
- Phlegm passed short text inference at none, low, high and max effort and a plain and streamed tool-call round trip.
- `phlegm serve` passed 8K and 32K recall at 10%, 50% and 90% depth with the default bridge timeout.
  The three 32K runs took 61.5, 49.0 and 64.8 minutes respectively. The 131K midpoint returned the
  exact key. Its 12 h 59 min 55 s of wall time included two standby-correlated gaps totaling
  8 h 12 min 40 s. The 4 h 47 min 15 s outside the gaps include request overhead and decode.
  The 131K 10% retry also returned the exact key. Full prefill was first observed at 3 h 47 min
  and the response completed at 3 h 50 min, with brief standby intervals. The 90% recall returned
  `ONYX-3179` exactly. The observer saw full prefill at 4 h 6 min, and the response finished at
  4 h 9 min. Three power events exclude that interval from clean timing. A subsequent packed-key
  run returned the exact 90%-depth key after 89 min 27 s of profiled prefill, with zero power and
  PCI context events during the request. The 1M run waits for a faster prefill path and validation
  of its memory footprint.
  The 18,465-token candidate matched all 33 terminal greedy IDs and missed the 5% speed
  threshold in both run orders, so it was rejected.
  [Long-context evidence](specs/open-engine/plans/inkling2-mini-production-bar.md#phlegm-text-integration).
- Native host vision matched the pinned GGUF reference above 0.9999 correlation through 1,792 px. Standalone
  NPU vision attention and projection probes passed, including the 42,437-key stream for 4,096 px.
  Phlegm passed the NPU image smoke in JSON and SSE. The v9 tower missed the 0.9999 correlation gate at
  896, 1,792 and 4,096 px. The assembled v11 runtime with split keys and values and FP16 input rounding
  passed all seven fixtures, including 0.99990436 at 4,096 px in 345.81 s. Phlegm passed all eight expanded
  image QA cases. Full-resolution OCR kept 10,609 image rows and returned the expected key in 1,787.77 s.
  Two CPU Phlegm image requests matched plain decode with DSpark and accepted 53 of 91 proposals.
  The NPU pair matched the first six image responses and accepted 138 of 227 DSpark proposals. It hit an
  expert dispatch timeout on the 1,792-pixel case with DSpark enabled. The fresh-server retry matched the
  saved off response and accepted 28 of 41 proposals. The fresh 4,096-pixel DSpark OCR run matched the
  saved plain-decode stream and accepted 35 of 46 proposals. Its Windows Modern Standby event excludes
  that run from performance comparisons.
- Inkling's CPU speculative verification and DSpark feature captures matched direct replay at every
  eight-token acceptance length and in four rollback cases around the sliding-window boundary.
  The corrected Phlegm NPU shared image matched direct decode bit for bit in all 18 forced
  acceptance and rollback cases at 5- and 1,023-token prefixes, including the subsequent draft
  proposals and target logits.
  The Unsloth DSpark CPU oracle consumed captured features and matched a six-token greedy replay.
  Native CPU DSpark matched all 21 oracle proposals using the same borrowed weights and target features.
  The AVX2 Q8_0 draft head cut its warmed projection time from 55.01 to 10.05 ms and matched all 42
  scalar proposal IDs across short prompts and the 1,024-token draft window boundary.
  The small-block Q8_0 projection also preserved all draft logits. Paired CPU replay measured
  1.16–1.48× faster full drafts across six positions. Phlegm throughput for that change remains open.
  Both Phlegm DSpark builds preserved the short streamed outputs. The optimized pair had 1.29× code
  throughput and 0.80× repetition throughput compared with plain decode.
  Phlegm also matched all 24 greedy output IDs with and without DSpark after both a five-token prefix
  and a 1,023-token prefix that crosses the sliding window during decode.
  The corrected bundle matched plain and speculative HTTP streams in both short workloads. It
  sped up code continuation and slowed repetition in the off-first screening run. DSpark remains
  opt-in. Phlegm prompt lookup matched streams and was slower in both benchmark orders.
  The optional two-row Q8 head matched verification logits bit for bit and halved isolated
  two-row head time. The normal Phlegm HTTP bracket also matched streams at 83 and 1,320 prompt
  tokens. Code improved in both orders and repetition reversed. Control drift exceeded 12%.
- IQ4_NL remains the shipping candidate after the three-way 8,192-token Vulkan comparison. Unsloth's
  UD-Q4_K_XL was closer to the CPU BF16 reference on this prompt. Its mean KL was 0.002320 nats
  versus 0.006193 for IQ4_NL. The existing NPU expert kernels support IQ4_NL. The Unsloth model
  requires native NVFP4 block and decode kernels.
- The clean `phlegm bench --development` sweep measured 29.1–36.1 tokens/s prefill and
  2.2–2.6 tokens/s decode at 512–4,096 tokens on the Ryzen AI 9 HX PRO 370. The published
  `v0.1.0` CLI rejects the current adapter identity. Remaining work includes default-route attention
  and expert performance, the 1M recall, and release-build feature and
  `phlegm bench` runs.
- The shared singleton candidate cut 32-step decode time by 10.6–17.7% against the normal
  Phlegm bundle after 512 prompt tokens and preserved all 33 greedy IDs in a clean bracket.
  Matching the singleton dense and Q8 expert arithmetic passed all 18 verification cases.
  The tracked exporter offers the route under `--singleton-decode`. The rebuilt image passed
  the mixed operator fixture and matched both focused rollback cases. Through `phlegm serve`,
  it preserved the streamed output and cut decode time by 9.9–15.0% after a 1,320-token prompt.
  Sampled private memory was up 5.0 GiB. Standard exports omit this route and its artifacts.
- OFLM side covers the registry, application integration, benchmark page, README row and #240.

### Others

Not audited. Local evidence to start from:

- Ternary Bonsai 2 27B: OPEN-QUANT-T2, OPEN-CONVERT-PRISM-TERNARY;
  [bonsai2-dflash2.md](specs/open-engine/plans/archive/bonsai2-dflash2.md).

## Honorable mention

Other models we support and test, but do not recommend (#240 discussion). They are not top tier,
so the bar does not gate them.

| Model | Reason | Local evidence |
|---|---|---|
| Qwen3.8-27B | Removed from #240: decode about 2.2 tok/s on the open engine | [qwen38-main-rebaseline.md](specs/open-engine/plans/qwen38-main-rebaseline.md), [qwen35-27b-bringup.md](specs/open-engine/plans/qwen35-27b-bringup.md) |

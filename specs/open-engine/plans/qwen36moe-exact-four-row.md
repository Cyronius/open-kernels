# Exact four-row verification for Qwen3.6-35B-A3B

Four-row verification reuses each projection weight stream across four tokens. It runs DeltaNet,
attention and routed experts in decode order and keeps intermediate state for partial commits.
The CLI can chain three MTP drafts and rewrites the accepted MTP cache rows from verified hidden
states. With fewer than four available context positions, generation uses plain decode.

## Export and run

For the merged verify image, export with `VUX_ROWS=4 VUX_TAB_NORTH=1`. The two-row export remains
the default. Both use the existing per-row DeltaNet arithmetic. Four-row verification uses two passes
of the two-row vocabulary head unless the native Q6 four-row head was exported.

- `QWEN36MOE_VERIFY_HEAD4=1` enables one Q6 weight stream for both row pairs. The two-row head
  remains available for Q8 fallback.
- `QWEN36MOE_DRAFT_VOCAB=1` exports an optional Q6 head with 32,768 draft tokens. The main-model
  verifier still scores the full vocabulary. The full-vocabulary draft is the export default.
  `OFLM_OPEN_DRAFT_HEAD=0` uses it on a set that also has the trimmed head.

Set `OFLM_OPEN_MTP=1 OFLM_OPEN_VERIFY=1` for the CLI's `--spec-mtp 120` code benchmark.
Use `--verify-check N --gemm-block --ids-file PREFIX --continuation-ids-file CONTINUATION` with
`OFLM_OPEN_VERIFY=1` to check fixed tokens, partial commits and the next plain step bit for bit.

## Measurements

Qwen3.6-35B-A3B-UD-Q4_K_S on Strix Halo, Linux `7.2.15-1-omarchy`, XRT 2.27.0, firmware
1.1.2.65, mlir-aie 1.4.2 and Peano `21.0.0.2026080301+c9c5ecb7`. The clean Arbiter comparison
used the 204-token `code_a` prefix and 120 generated tokens. All three arms matched plain greedy.
The four-row arms used the optional trimmed draft and the two-row arm used the full vocabulary.

| Verifier | Plain, ms/token | Speculative, ms/token | Verify, ms/pass |
|---|---:|---:|---:|
| Original exact two-row | 71.7 | 69.7 | 118.8 |
| Exact four-row | 71.5 | 62.7 | 198.9 |
| Exact four-row, single-stream Q6 head | 71.4 | 62.0 | 196.7 |

The original clean comparison is in `continuation-gates/ab-final-quiet-20261201-123848/summary.log`
(SHA-256 `4c26c3a9ea3590e9b2ee0ccbc40ee0f7f7ecb10c10c75bef7de75fa312e98509`).

A later NPU-reserved comparison of both draft vocabularies used the same exact four-row kernels
while GPU training was active. Both drafts matched plain greedy. The full-vocabulary arms took
89.8 and 91.8 ms/token, and the trimmed arm took 84.2 ms/token. Their plain controls were 102.7,
110.1 and 109.7 ms/token respectively, so these are diagnostic timings. Draft work alone took
60.7 ms per cycle with either full-vocabulary control and 25.2 ms per cycle with the trimmed head.
See `continuation-gates/draft-scope-UaGPuY/summary.log` (SHA-256 prefix `ebbdce1cafd9`).

The previous exact four-row export with the single-stream Q6 head passed eight fixed prose chunks
(148 cycles total), plus 18 cycles crossing 4,096, 8,192 and 32,768 after block prefill. Each kept
row and post-commit step matched plain logits bit for bit. The chunk log SHA-256 prefixes are
`fc9f75479680`, `8f92e1542f46`, `b96fc54902b1`, `5171f8144a09`, `a9dfa30a9ef4`,
`860cea2583fc`, `2f5a91b3c5ce` and `cc18f04da365`. The three boundary prefixes are
`17e802e48eb5`, `a7e067775307` and `cbde5a43dc26`. The Q8 fallback passed four strict prose
cycles (SHA-256 prefix `c96b1c967c55`). These logs are under `continuation-gates/`.

For the scoped commit, rebuilding the four merged streams and both Q6 heads reproduced all six
instruction binaries. The fullest core used 15,344 B of the 16,384 B program budget, and the
four-row vocabulary head used 5,408 B. The kernel build log SHA-256 prefix is `6f36156dd460`.
The rebuilt CLI passed eight strict prose cycles each with native Q6, the Q8 fallback, and the
older two-row kernel set. Both draft vocabularies matched plain greedy for 120 code tokens.
In that NPU-reserved diagnostic, full-vocabulary drafting took 65.2 ms/token versus 71.6 plain,
and trimmed drafting took 74.3 versus 89.4 plain. The difference in plain controls limits
comparison across arms. The 206-position context check matched greedy with zero verify cycles.
See `continuation-gates/scoped-commit-pCLrD1/summary.log` (SHA-256 prefix `0774a785a721`).

## DeltaNet experiments

The exact four-row front moves 825,753,600 padded state bytes per pass across 30 linear layers.
Its latency includes projections, convolution glue, DeltaNet, post, norms and routing. In a
clean eight-cycle comparison, the original fronts averaged 102.33 ms/pass. Skipping recurrence
and copy work with identical DMA cut 1.72 ms. Batching copies cut 0.20 ms and passed the strict
checks. The ablation's output and state were invalid by design. See
`deltanet/profile-MTNLVT/summary.log` (SHA-256 prefix `1972993f29e7`).

Keeping state on the cores across all four rows reduced calculated DDR state traffic by 57%.
Both stripe widths passed strict code checks. The 16-column front regressed by 34.75 ms/pass
between nearly identical controls in an NPU-reserved diagnostic. The 32-column front was still
24–30 ms/pass slower than the controls in a second diagnostic with GPU training active.
See `deltanet/stripe-diagnostic-0mAatm/summary.log` and
`deltanet/diagnostic-hRMEN1/summary.log` (SHA-256 prefixes `605a1f8fcd45` and `12c5b357d1c3`).
The three variants are archived in `deltanet/prototype-src-xGEOMC/delta-net-prototypes.patch`
(SHA-256 prefix `674ceb33a797`). The earlier joint DeltaNet reordered the recurrence and failed
the fixed-prose quality checks.

Log paths above are relative to the local `.plans/qwen36-tools/` scratch directory. Full advertised
context and serving benchmarks for the four-row route are open. The OFLM registry, server and
benchmark page are separate from the kernel export.

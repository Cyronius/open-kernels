# Results (2026-12-02), preliminary

One CPU run, 12 threads, seed 4791. Teacher Q4_K_M, student Qwen3.5-9B-Base BF16. Held-out set: 6 excerpts, 72 scored positions.
Raw numbers: run-cpu-1/metrics.json. Manifest with teacher SHA-256 and token IDs: run-cpu-1/manifest.json.
Trained patches (bf16_forward.pt, q4_forward.pt) are not committed.

| Arm | KL to teacher | KL delta vs control | NLL | NLL delta vs control | Q4 codes changed |
|---|---|---|---|---|---|
| Control (untouched Base, packed Q4_0) | 0.3597 | 0 | 2.6192 | 0 | 0 |
| BF16-forward training | 0.3461 | -0.0136 | 2.6446 | +0.0254 | 2.46% |
| Q4-forward training | 0.3381 | -0.0216 | 2.6263 | +0.0071 | 2.55% |

Q4-forward KL is 0.0080 lower than BF16-forward and its NLL is 0.0183 lower. The gap is small. With 6 documents and 72 positions it is not a quality claim.
No per-document spread or repeat seed was run, so the gap has no error bar. Both arms made NLL worse than the control.
The Q4 forward check against the packed baseline passed before training (the runner raises if not).

Environment notes:
- `arbiter run` fails here with "Cannot initialize the Windows Job Object". Use `arbiter hold --cpu 12 --memory-mb 28000 --eta 90m`, run Python directly, then `arbiter release --all`.
- Local PyTorch is CPU-only. `flash-linear-attention` is missing, so the linear attention layers use a slow reference path.
- Git on Windows may convert the excerpt files to CRLF. That changes token IDs. Run from LF files, or check the manifest token IDs.
- The older character-model numbers in CLAUDE-HANDOFF.md are not 9B results.

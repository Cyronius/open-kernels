# Status at commit time (2026-12-02)

Base snapshot: Qwen/Qwen3.5-9B-Base, 18.0 GiB, at C:\code\model-experiments\models\Qwen3.5-9B-Base (not committed).
Run: `qwen9b_pilot.py --threads 12` on CPU, output in C:\code\model-experiments\qwen9b-distillation\run-cpu-1 (not committed).
Teacher logit cache for all 18 excerpts finished. The Base model was loading for the baseline arm. No 9B scores exist yet.
Do not read the character-model numbers in CLAUDE-HANDOFF.md as 9B results.

Environment notes:
- `arbiter run` fails here with "Cannot initialize the Windows Job Object". Use `arbiter hold --cpu 12 --memory-mb 28000 --eta 90m`, run Python directly, then `arbiter release --all`.
- Local PyTorch is CPU-only (2.13.0+cpu). A request over the free memory waits in the Arbiter queue.

# Qwen3.5-9B distillation handoff

Josh wants an empirical answer to one question. With a frozen Q4 teacher and BF16 student weights, does computing the distillation loss through the student's Q4 forward pass improve the final packed student?

## Where to continue

The runnable pilot, README, 12 training excerpts, 6 held-out excerpts and verification.json are beside this file. The local experiments repository is C:\code\model-experiments. Use C:\code for durable project work. The prior session staged the runner in Temp because the repository was outside its writable roots.

The teacher is C:\code\model-experiments\models\stock9\Qwen3.5-9B-Q4_K_M.gguf. The adjacent 9B Q8 file is the post-trained model used for a packing check. Both student arms need the same original Qwen/Qwen3.5-9B-Base BF16 snapshot. The prior session found no such snapshot in the locations it searched. Its RunPod and Hugging Face network checks failed, and its Arbiter reservations received Windows access denied. Check the resources actually available in this session. Coordinate heavy compute and large downloads through Arbiter and respect host permissions and existing reservations.

## Experiment

Read README.md and qwen9b_pilot.py. Use the unchanged Base model quantized to Q4 as the control. The two other runs update only the final FFN down projection against full-vocabulary teacher KL at temperature 1. One student computes training logits through BF16 weights. The other uses Q4_0 weights in its linear layers with a straight-through gradient. Evaluate all three through the same packed Q4_0 path. The teacher uses Q4_K_M. The student representation is defined by the runner and uses BF16 embeddings, convolutions and normalization. Each run records the actual teacher hash, scored positions and paired per-document metrics.

Run the paired pilot when the Base checkpoint and suitable compute are available. Report held-out KL, ground-truth next-token NLL, token counts, deltas against the untouched control and fraction of trained Q4 codes that changed. With six held-out excerpts, treat small differences as preliminary. Keep real 9B scores separate from fixture checks.

## Evidence so far

There are no completed 9B training scores. On 256 blocks (8,192 values) sampled from the real Q8 model's final down projection, all 4,608 Q4_0 packed bytes matched the GGUF library. All three run paths passed a small CPU fixture including patch save and reload. The Q4_K_M teacher vocabulary loaded with 248,320 entries.

Earlier character-model pilot only: packed BF16-forward student KL 0.4344, NLL 2.4705. Packed Q4-forward student KL 0.4385, NLL 2.4721. Untouched packed student NLL 2.4495.

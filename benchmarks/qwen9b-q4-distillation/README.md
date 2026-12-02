# Qwen3.5-9B paired Q4 distillation pilot

The local Qwen3.5-9B Q4_K_M GGUF supplies teacher logits. Both students start from the same original Hugging Face Qwen3.5-9B-Base BF16 snapshot. The untouched Base model supplies a third, untrained control. Each training branch updates the final feed-forward down projection. AdamW maintains an FP32 master for this projection and casts it to BF16 for each forward pass.

The BF16 branch computes training KL through BF16 text weights. The Q4 branch runs text linear projections, including the vocabulary projection, through GGML Q4_0 quantization and dequantization to BF16. A straight-through gradient updates the trainable projection. Embeddings, biases, convolution and normalization retain their loaded precision. This defines the student representation for this experiment. A llama.cpp mixed-precision GGUF export requires a separate parity check.

Evaluation reconstructs linear weights from packed Q4_0 blocks in both branches. The trained projection is saved and reloaded. The runner checks initial Q4-forward scores against the untouched packed baseline before training. It records full-vocabulary forward KL from the Q4 teacher, next-token negative log-likelihood, the counts of scored positions and the fractions of trained codes and scales that changed.

## Inputs and execution

The bundled UTF-8 text files contain 12 training and 6 held-out excerpts from distinct locations in [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt). Each filename gives the starting line from the source extract. The default pilot uses at most 128 tokens and scores 12 positions per document. These small splits serve as a functional pilot. A quality claim requires more independent held-out documents.

Run from this directory on a host with PyTorch, Transformers with Qwen3.5 support, Accelerate, NumPy, and llama-cpp-python with Qwen3.5 GGUF support. For example, on the shared machine with a GPU-capable version of PyTorch and the BF16 Base snapshot in place, use

```powershell
arbiter run --exclusive gpu --label 'Qwen 9B paired Q4 pilot' --eta 10m -- python -B qwen9b_pilot.py --student C:\path\to\Qwen3.5-9B-Base --device cuda
```

The teacher defaults to the local stock9 Q4_K_M file and CPU inference with two threads. Use `--teacher` to select a different path. Set `--teacher-gpu-layers -1` for a GPU-enabled llama.cpp installation with enough memory. The teacher is closed before loading a student. Each invocation makes a new run directory. The manifest records the teacher SHA-256, data, token IDs, scored indices and settings. The results include per-document sums and token-weighted means. Compare the two trained branches directly and against the untrained control.

The short verification command checks parity with the GGUF reference implementation on a sample from the local post-trained 9B Q8 weight file. It also exercises training, export, reload and scoring on a small CPU fixture.

```powershell
python -B verify_pilot.py C:\code\model-experiments\models\stock9\Qwen3.5-9B-Q8_0.gguf
```

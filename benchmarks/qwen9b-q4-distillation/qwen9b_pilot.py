"""Paired Qwen3.5-9B distillation. Reads local checkpoints and UTF-8 documents.
Student deployment uses GGML Q4_0 blocks for text linear weights, including
the output head; embeddings, convolutions, biases and norms retain their dtype.
Only the final FFN down projection is trained. Both branches start from Base.
"""
import argparse
import gc
import json
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def pack(weight):
    """Reference GGML Q4_0, including the signed maximum and fp16 scale."""
    x = weight.detach().to(torch.float32).reshape(-1, 32)
    largest = x.gather(1, x.abs().argmax(1, keepdim=True))
    d = largest / -8
    inverse = torch.where(d == 0, 0, 1 / d)
    code = (x * inverse + 8.5).floor().clamp(0, 15).to(torch.uint8)
    return d.to(torch.float16), code[:, :16] | (code[:, 16:] << 4)


def unpack(parts, shape, dtype):
    scale, packed = parts
    code = torch.cat((packed & 15, packed >> 4), dim=1)
    return ((code.float() - 8) * scale.float()).reshape(shape).to(dtype)


@torch.no_grad()
def freeze_quantized_body(model, target):
    # Chunk large matrices (especially the vocabulary projection).
    for module in model.modules():
        if isinstance(module, nn.Linear) and module is not target:
            for block in module.weight.split(64):
                block.copy_(unpack(pack(block), block.shape, block.dtype))


class TrainProjection(nn.Module):
    def __init__(self, original, quantized):
        super().__init__()
        self.master = nn.Parameter(original.weight.detach().float())
        self.register_buffer("bias", original.bias)
        self.quantized = quantized

    def forward(self, x):
        w = self.master.to(torch.bfloat16)
        if self.quantized:
            deployed = unpack(pack(w), w.shape, w.dtype)
            w = deployed + (w - w.detach())
        return F.linear(x, w, self.bias)


def load_text_model(path, device):
    from transformers import AutoModelForImageTextToText
    full, info = AutoModelForImageTextToText.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16,
        output_loading_info=True, device_map={"": device})
    if info["missing_keys"] or info.get("mismatched_keys"):
        raise ValueError(f"Incomplete student checkpoint: {info}")
    backbone = full.model.language_model
    head = full.lm_head
    # Drop the vision encoder. The text path is shared with the multimodal model.
    class TextOnly(nn.Module):
        def __init__(self, body, head):
            super().__init__()
            self.body, self.head = body, head

        def forward(self, ids, positions):
            hidden = self.body(input_ids=ids[None], use_cache=False).last_hidden_state
            return self.head(hidden[0, positions]).float()

    result = TextOnly(backbone, head).eval().requires_grad_(False)
    if len(result.body.layers) != 32 or result.head.weight.shape[1] != 4096:
        raise ValueError("Expected Qwen3.5-9B text architecture")
    return result


def doc_files(folder):
    files = sorted(folder.glob("*.txt"))
    if not files:
        raise ValueError(f"No UTF-8 text files in {folder}")
    return files


def cache_teacher(args, output):
    from llama_cpp import Llama
    from transformers import AutoTokenizer
    student_tok = AutoTokenizer.from_pretrained(args.student, local_files_only=True)
    teacher = Llama(model_path=str(args.teacher), n_ctx=args.context, n_batch=args.context,
                    n_threads=args.threads, n_gpu_layers=args.teacher_gpu_layers,
                    logits_all=True, verbose=False)
    if teacher.n_vocab() != len(student_tok):
        # HF can pad its output projection beyond the tokenizer length.
        if teacher.n_vocab() < len(student_tok):
            raise ValueError("Teacher vocab does not cover the student tokenizer")
    seen = set()
    rows = []
    for split, folder in (("train", args.train), ("test", args.test)):
        for path in doc_files(folder):
            text = path.read_text(encoding="utf-8").strip()
            ids = student_tok.encode(text, add_special_tokens=False)[:args.context]
            teacher_ids = teacher.tokenize(text.encode(), add_bos=False, special=False)[:args.context]
            if ids != teacher_ids:
                raise ValueError(f"Tokenizer mismatch in {path}")
            signature = tuple(ids)
            if signature in seen:
                raise ValueError(f"Duplicate tokenized document prefix: {path}")
            seen.add(signature)
            if len(ids) < 3:
                raise ValueError(f"Document too short: {path}")
            pos = np.linspace(0, len(ids)-2, min(args.positions, len(ids)-1), dtype=np.int64)
            teacher.reset()
            teacher.eval(ids[:-1])
            target = torch.from_numpy(teacher.scores[pos].copy()).float().log_softmax(-1)
            cache = output / f"teacher-{len(rows):04d}.npy"
            np.save(cache, target.numpy(), allow_pickle=False)
            rows.append(dict(split=split, path=str(path), ids=ids, positions=pos.tolist(),
                             target=cache.name, prefix_sha256=hashlib.sha256(
                                 np.asarray(ids,dtype="<i4").tobytes()).hexdigest()))
    teacher.close()
    return rows


def values(model, row, root, device):
    ids = torch.tensor(row["ids"], device=device)
    pos = torch.tensor(row["positions"], device=device)
    ref = torch.from_numpy(np.load(root / row["target"], allow_pickle=False)).to(device)
    logits = model(ids[:-1], pos)
    if logits.shape != ref.shape:
        raise ValueError(f"Output vocabulary mismatch: student {logits.shape}, teacher {ref.shape}")
    logp = logits.log_softmax(-1)
    return F.kl_div(logp, ref, reduction="sum", log_target=True), F.nll_loss(
        logp, ids[pos+1], reduction="sum"), len(pos)


@torch.no_grad()
def evaluate(model, rows, root, device):
    records = []
    for row in rows:
        if row["split"] == "test":
            kl, nll, count = values(model, row, root, device)
            records.append(dict(document=row["path"], tokens=count, kl_sum=kl.item(),
                                nll_sum=nll.item()))
    count = sum(r["tokens"] for r in records)
    return dict(tokens=count, kl=sum(r["kl_sum"] for r in records)/count,
                nll=sum(r["nll_sum"] for r in records)/count, documents=records)


def run_arm(args, rows, root, name, baseline=None):
    model = load_text_model(args.student, args.device)
    mlp = model.body.layers[-1].mlp
    target = mlp.down_proj
    if name == "baseline":
        freeze_quantized_body(model, None)
        return evaluate(model, rows, root, args.device)

    qat = name == "q4_forward"
    if qat:
        freeze_quantized_body(model, target)
    adapter = TrainProjection(target, qat)
    mlp.down_proj = adapter
    if qat and baseline is not None:
        initial = evaluate(model, rows, root, args.device)
        for key in ("kl","nll"):
            if not math.isclose(initial[key], baseline[key], rel_tol=1e-5, abs_tol=1e-5):
                raise RuntimeError(f"Q4 forward and exported baseline disagree on {key}")
    opt = torch.optim.AdamW([adapter.master], lr=args.lr, weight_decay=0)
    train = [r for r in rows if r["split"] == "train"]
    rng = np.random.default_rng(args.seed)
    for _ in range(args.epochs):
        for idx in rng.permutation(len(train)):
            opt.zero_grad(set_to_none=True)
            kl, _, count = values(model, train[idx], root, args.device)
            (kl/count).backward()
            opt.step()
    if not qat:
        freeze_quantized_body(model, target)
    # Reload the actual packed trained projection for scoring.
    w = adapter.master.detach().to(torch.bfloat16)
    scale, codes = pack(w)
    patch = root / (name + ".pt")
    torch.save(dict(scale=scale.cpu(), codes=codes.cpu(), shape=tuple(w.shape)), patch)
    data = torch.load(patch, weights_only=True, map_location=args.device)
    original_scale, original_codes = pack(target.weight)
    diff = original_codes ^ codes
    changed = int(((diff & 15) != 0).sum()) + int(((diff >> 4) != 0).sum())
    changed_scales = int((original_scale != scale).sum())
    with torch.no_grad():
        target.weight.copy_(unpack((data["scale"], data["codes"]), data["shape"], w.dtype))
    mlp.down_proj = target
    metrics = evaluate(model, rows, root, args.device)
    metrics["changed_code_fraction"] = changed / w.numel()
    metrics["changed_scale_fraction"] = changed_scales / scale.numel()
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    folder = Path(__file__).resolve().parent
    p.add_argument("--student", type=Path, required=True,
                   help="Local Hugging Face Qwen3.5-9B-Base BF16 snapshot")
    p.add_argument("--teacher", type=Path, default=Path(
        "C:/code/model-experiments/models/stock9/Qwen3.5-9B-Q4_K_M.gguf"))
    p.add_argument("--train", type=Path, default=folder/"train")
    p.add_argument("--test", type=Path, default=folder/"test")
    p.add_argument("--output", type=Path, default=folder/time.strftime("run-%Y%m%d-%H%M%S"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--teacher-gpu-layers", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--positions", type=int, default=12)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=4791)
    args = p.parse_args()
    if not args.teacher.is_file() or not (args.student/"config.json").is_file():
        p.error("Supply the existing Q4 GGUF teacher and local BF16 Base snapshot")
    if (args.context < 3 or min(args.threads,args.positions,args.epochs) < 1
            or not math.isfinite(args.lr) or args.lr <= 0):
        p.error("Invalid optimization or dataset dimensions")
    doc_files(args.train)
    doc_files(args.test)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    with args.teacher.open("rb") as source:
        teacher_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    rows = cache_teacher(args, args.output)
    (args.output/"manifest.json").write_text(json.dumps(
        {"arguments":vars(args),"teacher_sha256":teacher_sha256,"documents":rows},
        default=str, indent=2), encoding="utf-8")
    results = {}
    for name in ("baseline","bf16_forward","q4_forward"):
        results[name] = run_arm(args, rows, args.output, name, results.get("baseline"))
        (args.output/"metrics.json").write_text(json.dumps(results,indent=2), encoding="utf-8")
        print(name, {k:v for k,v in results[name].items() if k != "documents"}, flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

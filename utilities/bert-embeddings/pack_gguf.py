"""Pack a supported Q8_0 embedding GGUF using the pinned CPU NPUE packer."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import gguf
import numpy as np
from safetensors.numpy import save_file

from extend_npue import Reader, Writer, extend
from stage_gte_gguf import stage as stage_gte

FUSED = Path(__file__).resolve().parents[2] / "open_kernels" / "designs" / "bert_fused"


MODELS = {
    "all-MiniLM-L6-v2": ("bert", "sentence-transformers/all-MiniLM-L6-v2", 256),
    "bge-small-en-v1.5": ("bert", "BAAI/bge-small-en-v1.5", 512),
    "bge-base-en-v1.5": ("bert", "BAAI/bge-base-en-v1.5", 512),
    "bge-large-en-v1.5": ("bert", "BAAI/bge-large-en-v1.5", 512),
    "nomic-embed-text-v1.5": ("nomic-bert", "nomic-ai/nomic-embed-text-v1.5", 8192),
    "Alibaba-NLP/gte-multilingual-base": ("new", "Alibaba-NLP/gte-multilingual-base", 8192),
}

BERT_TOP = {
    "token_embd.weight": "embeddings.word_embeddings.weight",
    "position_embd.weight": "embeddings.position_embeddings.weight",
    "token_types.weight": "embeddings.token_type_embeddings.weight",
    "token_embd_norm.weight": "embeddings.LayerNorm.weight",
    "token_embd_norm.bias": "embeddings.LayerNorm.bias",
}
NOMIC_TOP = {
    "token_embd.weight": "embeddings.word_embeddings.weight",
    "token_types.weight": "embeddings.token_type_embeddings.weight",
    "token_embd_norm.weight": "emb_ln.weight",
    "token_embd_norm.bias": "emb_ln.bias",
}
BERT_LAYER = {
    "attn_q": "attention.self.query",
    "attn_k": "attention.self.key",
    "attn_v": "attention.self.value",
    "attn_output": "attention.output.dense",
    "attn_output_norm": "attention.output.LayerNorm",
    "ffn_up": "intermediate.dense",
    "ffn_down": "output.dense",
    "layer_output_norm": "output.LayerNorm",
}
NOMIC_LAYER = {
    "attn_qkv.weight": "attn.Wqkv.weight",
    "attn_output.weight": "attn.out_proj.weight",
    "attn_output_norm.weight": "norm1.weight",
    "attn_output_norm.bias": "norm1.bias",
    "ffn_up.weight": "mlp.fc11.weight",
    "ffn_gate.weight": "mlp.fc12.weight",
    "ffn_down.weight": "mlp.fc2.weight",
    "layer_output_norm.weight": "norm2.weight",
    "layer_output_norm.bias": "norm2.bias",
}


def field(reader, key):
    entry = reader.fields.get(key)
    if entry is None:
        raise ValueError(f"GGUF is missing {key}")
    return entry.contents()


def wordpiece_token(token):
    special = token[1:-1] if token.startswith("[") and token.endswith("]") else ""
    if special in {"PAD", "UNK", "CLS", "SEP", "MASK"} or special.startswith("unused"):
        return token
    # GGUF's WordPiece conversion marks word starts using U+2581.
    return token[1:] if token.startswith("\u2581") else "##" + token


def stage_wordpiece(reader, directory, arch, length):
    nomic = arch == "nomic-bert"
    width, layers, heads, intermediate = (
        field(reader, f"{arch}.{key}")
        for key in ("embedding_length", "block_count", "attention.head_count", "feed_forward_length")
    )
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    vocab = [wordpiece_token(token) for token in field(reader, "tokenizer.ggml.tokens")]
    if field(reader, "tokenizer.ggml.model") != "bert" or len(vocab) != tensors["token_embd.weight"].shape[1]:
        raise ValueError("GGUF vocabulary does not match the WordPiece embedding tensor")
    if any(not token or "\n" in token or "\r" in token for token in vocab):
        raise ValueError("invalid WordPiece vocabulary entry")

    mapping = dict(NOMIC_TOP if nomic else BERT_TOP)
    layer_mapping = NOMIC_LAYER if nomic else {
        f"{src}.{part}": f"{dst}.{part}"
        for src, dst in BERT_LAYER.items() for part in ("weight", "bias")
    }
    for i in range(layers):
        prefix = f"encoder.layers.{i}" if nomic else f"encoder.layer.{i}"
        mapping.update((f"blk.{i}.{src}", f"{prefix}.{dst}") for src, dst in layer_mapping.items())
    native = {}
    for key, target in mapping.items():
        tensor = tensors.get(key)
        if tensor is None:
            raise ValueError(f"GGUF is missing {key}")
        if tensor.tensor_type.name not in {"Q8_0", "F16", "F32"}:
            raise ValueError(f"unsupported tensor type for {key}")
        values = gguf.dequantize(tensor.data, tensor.tensor_type).reshape(tuple(reversed(tensor.shape)))
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite values in {key}")
        native[target] = values.astype(np.float32, copy=False)

    eps = field(reader, f"{arch}.attention.layer_norm_epsilon")
    config = {
        "model_type": "nomic_bert" if nomic else "bert", "hidden_size": width,
        "num_hidden_layers": layers, "num_attention_heads": heads, "intermediate_size": intermediate,
        "vocab_size": len(vocab), "type_vocab_size": int(tensors["token_types.weight"].shape[1]),
        "max_position_embeddings": length, "layer_norm_eps": eps,
    }
    if nomic:
        if field(reader, f"{arch}.rope.freq_base") != 1000.0 or width // heads != 64:
            raise ValueError("unexpected Nomic v1.5 rotary geometry")
        config.update(
            head_dim=64, layer_norm_epsilon=eps, rotary_emb_base=1000.0,
            rotary_emb_fraction=1.0, rotary_emb_interleaved=False, qkv_proj_bias=False,
            mlp_fc1_bias=False, mlp_fc2_bias=False, prenorm=False,
            activation_function="swiglu", hidden_act="silu",
        )
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8", newline="\n")
    save_file(native, directory / "model.safetensors")


def verify_projection(config, reader, arch, paired_gate=False):
    width = field(reader, f"{arch}.embedding_length")
    intermediate = field(reader, f"{arch}.feed_forward_length")
    gated = arch in ("nomic-bert", "new")
    if paired_gate:
        expected_gate = {"nomic-bert": "silu", "new": "gelu"}.get(arch)
        if expected_gate is None or config.get("bert_gate") != expected_gate or (width, intermediate) != (768, 3072):
            raise ValueError("on-core BERT gate design disagrees with the GGUF")
    elif "bert_gate" in config:
        raise ValueError("on-core BERT gate streams belong in gemm_rtp_gated")
    operations = {
        "qkv": (width, 3 * width),
        "attn_out": (width, width),
        "ffn_up": (width, (2 if gated else 1) * intermediate),
        "ffn_down": (intermediate, width),
    }
    seen = set()
    for stream in config["streams"]:
        op = stream["op"]
        if op in operations:
            if (stream["K"], stream["N"]) != operations[op]:
                raise ValueError(f"{op} projection geometry disagrees with the GGUF")
            if stream.get("output_n") != (intermediate if paired_gate and op == "ffn_up" else None):
                raise ValueError(f"unexpected {op} output width")
            seen.add(op)
    if seen != operations.keys():
        raise ValueError("projection design is missing encoder streams")


def design_file(design):
    """The design's description: a fused encoder's, or else the GEMM projection's."""
    for kind in ("bert_fused", "gemm_rtp_gated"):
        candidate = design / kind / "design.json"
        if candidate.exists():
            return candidate
    return design / "gemm_rtp" / "design.json"


NOMIC_PROMPTS = {name: f"{name}: " for name in ("search_document", "search_query", "clustering", "classification")}


def xlmr_table(data, packer):
    """The XLM-R tokenizer table that the packer tool makes from the GGUF's tokenizer.json."""
    with TemporaryDirectory() as directory:
        source, table = Path(directory) / "tokenizer.json", Path(directory) / "table.bin"
        source.write_text(field(data, gguf.Keys.Tokenizer.HF_JSON), encoding="utf-8")
        subprocess.run([str(packer.resolve(strict=True)), "xlmr-table", str(source), str(table)], check=True)
        return np.fromfile(table, np.uint8)


def pack_fused(data, gguf_path, design, packer, output, expected_hash):
    """One .npue for open_kernels/designs/bert_fused: its weight stream, the embedding tables and the tokenizer."""
    sys.path.insert(0, str(FUSED))
    from bert_ref import Model

    name = field(data, "general.name")
    arch, repo, limit = MODELS.get(name, (None, None, 0))
    width, heads, ffn = (field(data, f"{arch}.{key}") for key in ("embedding_length", "attention.head_count", "feed_forward_length"))
    widths = ((384, 12), (768, 12), (1024, 16)) if arch == "bert" else ((768, 12),)
    if (width, heads) not in widths or ffn != 4 * width:
        raise ValueError("the fused encoder supports the width-384, 768 and 1024 BERT, the Nomic v1.5 and the GTE embedding GGUFs")
    pool = {1: "mean", 2: "cls"}.get(field(data, f"{arch}.pooling_type"))
    if pool is None:
        raise ValueError("unsupported embedding pooling")
    meta = json.loads(design.read_text(encoding="utf-8"))
    model = Model.from_gguf(gguf_path)
    stream = model.weight_stream()
    rotary = model.rope is not None
    if (meta["layers"] != model.layers or meta["weight_bytes"] != stream.size or meta.get("width", 384) != width
            or bool(meta.get("rope")) != rotary or meta.get("gate") != model.gate):
        raise ValueError("fused encoder geometry disagrees with the GGUF")
    config = {
        "arch": "bert_fused_int8", "source_repo": repo, "source_sha256": expected_hash,
        "num_layers": model.layers, "num_heads": heads, "hidden": width, "head_dim": width // heads, "intermediate": ffn,
        "vocab_size": len(model.t["word"]), "pooling": pool, "l2_normalize": True,
        # A rotary model has no position table: the design's token count is its limit on this route.
        "max_seq_len": limit if rotary else min(limit, field(data, "bert.context_length"), len(model.t["position"])),
    }
    if model.gate:
        config["ffn_gate"] = model.gate
    if arch == "nomic-bert":
        config.update(prompts=NOMIC_PROMPTS, prompt_default="search_document")
    writer = Writer(config, flags=0)
    writer.add("fused.weights", stream, "U8", "fused", [stream.size])
    word = next(t for t in data.tensors if t.name == "token_embd.weight")
    if word.tensor_type == gguf.GGMLQuantizationType.Q8_0 and data.endianess == gguf.GGUFEndian.LITTLE:
        _, block_bytes = gguf.GGML_QUANT_SIZES[word.tensor_type]
        scales = word.data.reshape(-1, block_bytes).view("<f2")[:, 0]
        if not np.isfinite(scales).all():
            raise ValueError("non-finite Q8_0 word embedding scales")
        writer.add("embeddings.word.q8_0", word.data, "U8", "embedding", word.data.shape)
    else:
        writer.add("embeddings.word", model.t["word"], "F32", "embedding", model.t["word"].shape)
    if rotary:
        writer.add("rope.frequencies", model.rope, "F32", "embedding", [len(model.rope)])
    else:
        position = model.t["position"][:config["max_seq_len"]]
        writer.add("embeddings.position", position, "F32", "embedding", list(position.shape))
    writer.add("embeddings.token_type", model.t["type"][0], "F32", "embedding", [width])
    if arch == "new":
        table = xlmr_table(data, packer)
        writer.add("tokenizer.xlmr_table", table, "U8", "tokenizer", [table.size])
        writer.add("sparse.weight", model.t["sparse.weight"], "F32", "sparse", [1, width])
        writer.add("sparse.bias", model.t["sparse.bias"], "F32", "sparse", [1])
    else:
        vocab = [wordpiece_token(token) for token in field(data, "tokenizer.ggml.tokens")]
        if field(data, "tokenizer.ggml.model") != "bert" or len(vocab) != len(model.t["word"]):
            raise ValueError("GGUF vocabulary does not match the WordPiece embedding tensor")
        text = "".join(token + "\n" for token in vocab).encode("utf-8")
        writer.add("tokenizer.vocab", np.frombuffer(text, np.uint8), "U8", "tokenizer", [len(text)])
    writer.write(output)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_source(gguf_path, expected_hash):
    if sha256(gguf_path) != expected_hash:
        raise ValueError("GGUF SHA-256 mismatch")


def pack(gguf_path, design, packer, output, expected_hash, *, log=None):
    if output.exists():
        raise FileExistsError(output)
    require_source(gguf_path, expected_hash)
    data = gguf.GGUFReader(gguf_path)
    name = field(data, "general.name")
    if name not in MODELS:
        raise ValueError(f"unsupported embedding GGUF {name!r}")
    arch, repo, max_context = MODELS[name]
    description = design_file(design)
    fused = description.parent.name == "bert_fused"
    # The packers quantize the weights themselves, so an F16 or F32 source skips one quantization step.
    wider = fused or arch == "nomic-bert"
    types = {gguf.LlamaFileType.MOSTLY_Q8_0} | ({gguf.LlamaFileType.MOSTLY_F16, gguf.LlamaFileType.ALL_F32} if wider else set())
    if (field(data, "general.architecture") != arch or
            field(data, "general.file_type") not in {int(t) for t in types} or
            field(data, f"{arch}.attention.causal")):
        raise ValueError("expected the supported noncausal Q8_0 embedding GGUF")
    if fused:
        return pack_fused(data, gguf_path, description, packer, output, expected_hash)
    config = json.loads(description.read_text(encoding="utf-8"))
    layout = config["b_layout"]
    length = config["seq"]
    stored_context = field(data, f"{arch}.context_length")
    if arch != "nomic-bert":
        max_context = min(max_context, stored_context)
    elif stored_context != 2048:
        raise ValueError("expected Nomic v1.5's original 2048-token GGUF context")
    if not isinstance(length, int) or not 0 < length <= max_context:
        raise ValueError(f"projection context must be at most {max_context} tokens")
    if layout["tile_k"] != 64 or layout["tile_n"] not in (32, 48):
        raise ValueError("unsupported embedding projection tile")
    verify_projection(config, data, arch, description.parent.name == "gemm_rtp_gated")
    pool = {1: "mean", 2: "cls"}.get(field(data, f"{arch}.pooling_type"))
    if pool is None:
        raise ValueError("unsupported embedding pooling")

    with TemporaryDirectory(dir=output.parent) as directory:
        temporary = Path(directory)
        checkpoint = temporary / "checkpoint"
        if arch == "new":
            stage_gte(gguf_path, checkpoint)
        else:
            stage_wordpiece(data, checkpoint, arch, length)
        unaugmented = temporary / "packed.npue"
        packer_arch = {"bert": "bert", "nomic-bert": "nomic", "new": "gte"}[arch]
        subprocess.run([str(packer.resolve(strict=True)), packer_arch, str(checkpoint),
                        repo, pool, str(length), str(layout["tile_n"]), str(unaugmented)],
                       check=True, stdout=log)
        # Verify the pack against its selected design before making it visible.
        with Reader(unaugmented) as packed:
            if packed.config["max_seq_len"] != length or packed.config["hidden"] != field(
                data, f"{arch}.embedding_length"
            ):
                raise ValueError("packed encoder geometry disagrees with the requested design")
            if packed.entries["layer.0.attn_out"]["layout_hash"] != config["b_layout_hash"]:
                raise ValueError("packed encoder layout disagrees with the projection design")
        result = unaugmented
        if arch == "new":
            result = temporary / "with-sparse.npue"
            extend(unaugmented, gguf_path, result, length, gte_sparse_head=True)
        result.rename(output)


def cached_pack(gguf_path, design, packer, cache, expected_hash):
    require_source(gguf_path, expected_hash)
    here = Path(__file__).resolve().parent
    identity = {
        "gguf_sha256": expected_hash,
        "design_sha256": sha256(design_file(design)),
        "packer_sha256": sha256(packer),
        "scripts_sha256": {
            rel: sha256(here / rel)
            for rel in ("pack_gguf.py", "stage_gte_gguf.py", "convert_gte_gguf.py",
                        "extend_npue.py", "../../npu_offload/gemm_rtp/npue.py",
                        "../../open_kernels/designs/bert_fused/bert_ref.py",
                        "../../open_kernels/designs/bert_fused/gelu_lut.py")
        },
        "python_packages": {name: version(name) for name in ("gguf", "numpy", "safetensors")},
    }
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
    destination = cache / key
    output = destination / "model.npue"
    if not destination.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="packing-", dir=cache) as temporary:
            entry = Path(temporary) / "entry"
            entry.mkdir()
            packed = entry / "model.npue"
            pack(gguf_path, design, packer, packed, expected_hash, log=sys.stderr)
            (entry / "receipt.json").write_text(
                json.dumps({**identity, "npue_sha256": sha256(packed)}, sort_keys=True),
                encoding="utf-8",
            )
            try:
                entry.rename(destination)
            except OSError:
                # A concurrent cold run may already have published this key.
                if not destination.is_dir():
                    raise
    receipt = json.loads((destination / "receipt.json").read_text(encoding="utf-8"))
    if receipt != {**identity, "npue_sha256": sha256(output)}:
        raise ValueError(f"cached NPUE integrity check failed: {destination}")
    return output.resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("design", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--cache", type=Path, help="publish and reuse a checksummed NPUE cache entry")
    parser.add_argument("--packer", type=Path, required=True)
    parser.add_argument("--gguf-sha256", required=True)
    args = parser.parse_args()
    if (args.cache is None) == (args.output is None):
        parser.error("provide either an output pathname or --cache")
    if args.cache is not None:
        output = cached_pack(args.gguf, args.design, args.packer, args.cache, args.gguf_sha256)
        print(json.dumps({"pack_path": str(output), "gguf_sha256": args.gguf_sha256}))
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pack(args.gguf, args.design, args.packer, args.output, args.gguf_sha256)


if __name__ == "__main__":
    main()

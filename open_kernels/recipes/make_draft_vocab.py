#!/usr/bin/env python3
"""Write the draft head's vocabulary (OPEN-DRAFT-HEAD-VOCAB): the N tokens a drafter's trimmed head scores.

The MTP draft runs the output head over every token (248,320 rows) to propose one; a head over the N tokens a
model writes most often costs N / 248,320 of that and loses only drafts outside the set (the verify pass still
decides every token). The set is the top N of a frequency count over text the model family wrote, each corpus
weighted to one: token-id rows of answers (JSON lines with `answer_ids`) and memdraft's top-1 caches (`.npz`
with `top`). It is stored as a bitmap over the padded vocabulary, bit t = token t (little-endian bit order).

    python make_draft_vocab.py --vocab 248320 --real-vocab 248070 --n 32768 \
        --out data/qwen35_draft_vocab_32k.bits  CORPUS [CORPUS ...]
"""
import argparse
import json
from pathlib import Path

import numpy as np


def counts(path: Path, vocab: int) -> np.ndarray:
    c = np.zeros(vocab, np.int64)
    if path.suffix == ".npz":
        t = np.load(path)["top"]
        t = t[(t >= 0) & (t < vocab)]
        c += np.bincount(t, minlength=vocab)[:vocab]
    else:
        for line in path.open():
            if not line.endswith("\n"):
                break
            a = np.asarray(json.loads(line)["answer_ids"], np.int64)
            c += np.bincount(a[(a >= 0) & (a < vocab)], minlength=vocab)[:vocab]
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--vocab", type=int, required=True)
    ap.add_argument("--real-vocab", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--group", action="append", default=[], metavar="NAME=CORPUS[,CORPUS...]",
                    help="corpora counted together and weighted as one (default: each corpus is its own group)")
    ap.add_argument("corpora", nargs="*", type=Path)
    a = ap.parse_args()
    groups = [(str(p), [p]) for p in a.corpora]
    for g in a.group:
        name, _, paths = g.partition("=")
        groups.append((name, [Path(p) for p in paths.split(",")]))
    w = np.zeros(a.vocab)
    for name, paths in groups:
        c = sum(counts(p, a.vocab) for p in paths)
        print(f"{name}: {int(c.sum()):,} tokens, {int((c > 0).sum()):,} distinct")
        w += c / max(1, c.sum())
    w[a.real_vocab:] = -1                                    # padding rows never draft
    keep = np.sort(np.argsort(-w, kind="stable")[:a.n])
    for name, paths in groups:
        c = sum(counts(p, a.vocab) for p in paths)
        print(f"{name}: the set covers {c[keep].sum() / max(1, c.sum()):.3%} of its tokens")
    bits = np.zeros(a.vocab, np.uint8)
    bits[keep] = 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(np.packbits(bits, bitorder="little").tobytes())
    print(f"{a.out}: {a.n} of {a.vocab} tokens, {a.out.stat().st_size} B")


if __name__ == "__main__":
    main()

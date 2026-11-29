"""Pack a Q8_0 BERT GGUF (width 384, 12 heads, FFN 1536) for the fused encoder (2026-11-29).

    python open_kernels/designs/bert_fused/pack.py model.gguf packed/

Writes weights.bin (the NPU's weight stream) and model.npz (the embedding tables, LayerNorm parameters and
the int8 projections with their row scales). Needs the gguf package.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bert_ref import ELEMENT, Model  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('gguf', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    model = Model.from_gguf(a.gguf)
    model.save(a.out)
    weights = (a.out / 'weights.bin').read_bytes()
    report = {'gguf_sha256': hashlib.sha256(a.gguf.read_bytes()).hexdigest(), 'layers': model.layers,
              'weight_bytes': len(weights), 'elements': len(weights) // ELEMENT,
              'weights_sha256': hashlib.sha256(weights).hexdigest()}
    (a.out / 'pack.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()

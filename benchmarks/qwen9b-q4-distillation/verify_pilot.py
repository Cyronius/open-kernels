"""Short CPU-only checks. No full checkpoint forward or training pass."""
import argparse
import json
import mmap
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from gguf import GGMLQuantizationType as Q
from gguf import dequantize, quantize
from torch import nn

import qwen9b_pilot as pilot


def read_weight_blocks(path, wanted, nbytes):
    # Read only the header and one fixed-size sample from the selected tensor.
    scalar_bytes = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        offset = 0
        def take(fmt):
            nonlocal offset
            result = struct.unpack_from("<"+fmt, m, offset)
            offset += struct.calcsize("<"+fmt)
            return result[0]
        def string(read=False):
            nonlocal offset
            n = take("Q")
            offset += n
            return m[offset-n:offset].decode() if read else None
        def skip(t, count=1):
            nonlocal offset
            if t == 8:
                for _ in range(count):
                    string()
            elif t == 9:
                subtype = take("I")
                skip(subtype, take("Q"))
            else:
                offset += count * scalar_bytes[t]
        if m[:4] != b"GGUF":
            raise ValueError("Invalid GGUF signature")
        offset = 4
        if take("I") != 3:
            raise ValueError("Expected GGUF v3")
        tensors, entries = take("Q"), take("Q")
        alignment = 32
        for _ in range(entries):
            key = string(True)
            t = take("I")
            if key == "general.alignment" and t == 4:
                alignment = take("I")
            else:
                skip(t)
        selected = None
        for _ in range(tensors):
            name = string(True)
            dims = [take("Q") for _ in range(take("I"))]
            t, rel = take("I"), take("Q")
            if name == wanted:
                selected = (dims, t, rel)
        if selected is None:
            raise ValueError(wanted)
        dims, t, rel = selected
        start = ((offset + alignment - 1) // alignment)*alignment + rel
        return dims, Q(t), np.frombuffer(m[start:start+nbytes], np.uint8)


def check_blocks(path):
    name = "blk.31.ffn_down.weight"
    dims, kind, raw = read_weight_blocks(path, name, 34 * 256)
    if kind != Q.Q8_0:
        raise AssertionError(kind)
    weights = torch.from_numpy(dequantize(raw.reshape(256,34), kind)).bfloat16()
    aux, codes = pilot.pack(weights)
    reference = quantize(weights.float().numpy(), Q.Q4_0).reshape(-1,18)
    packed = torch.cat((aux.view(torch.uint8), codes), dim=1).numpy()
    np.testing.assert_array_equal(packed, reference)
    decoded = pilot.unpack((aux,codes), weights.shape, weights.dtype)
    expected = torch.from_numpy(dequantize(reference, Q.Q4_0)).bfloat16()
    assert torch.equal(decoded, expected)
    return {"file":str(path), "tensor":name, "gguf_dimensions":dims,
            "source_format":kind.name, "blocks":len(packed),
            "values":weights.numel(), "packed_bytes_compared":packed.size,
            "byte_mismatches":int((packed!=reference).sum())}


def smoke():
    # Small network exercises exactly the training, serialization and evaluation paths.
    # Metrics from this fixture are intentionally omitted.
    class Fixture(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(64,32)
            self.body = nn.Module()
            layer = nn.Module()
            layer.mlp = nn.Module()
            layer.mlp.down_proj = nn.Linear(32,32,bias=False)
            self.body.layers = nn.ModuleList([layer])
            self.head = nn.Linear(32,64,bias=False)
        def forward(self, ids, positions):
            x = self.emb(ids[positions])
            return self.head(x + self.body.layers[0].mlp.down_proj(x)).float()
    def fixture(*args):
        torch.manual_seed(913)
        return Fixture().bfloat16().eval().requires_grad_(False)
    original = pilot.load_text_model
    try:
        pilot.load_text_model = fixture
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for index,split in enumerate(("train","train","test")):
                ids = list(range(index, index+12))
                target = torch.randn(11,64).log_softmax(-1)
                file = f"target-{index}.npy"
                np.save(root/file,target.numpy())
                rows.append(dict(split=split,path=str(index),ids=ids,positions=list(range(11)),target=file))
            args = SimpleNamespace(student=None,device="cpu",lr=.002,epochs=3,seed=21)
            results = {}
            for arm in ("baseline","bf16_forward","q4_forward"):
                res = pilot.run_arm(args,rows,root,arm,results.get("baseline"))
                assert res["tokens"] == 11 and np.isfinite([res["kl"],res["nll"]]).all()
                results[arm] = res
            assert all((root/(arm+".pt")).is_file() for arm in ("bf16_forward","q4_forward"))
    finally:
        pilot.load_text_model = original


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("q8_check",type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    result = check_blocks(args.q8_check)
    smoke()
    print(json.dumps({"gguf_check":result,"three_arm_fixture":"passed"},indent=2))

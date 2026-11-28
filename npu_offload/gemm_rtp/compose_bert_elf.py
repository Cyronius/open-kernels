r"""compose_bert_elf: a BERT design set's GEMM streams and its attention image as one full ELF,
so a layer's projections and attention run in one hardware context (R-0003).

The ELF holds a `gemm` device whose kernels are the design's streams (`gemm:<op>_b<batch>`),
an `fa` device with the attention stream (`fa:attn`), and a `main` device with configure-only
kernels per set in two variants (`main:cfg_<set>_a` / `_b`, alternate them: F-0159). A runner
issues a configure only when the set changes. Built from the kept per-stream projects with
`open_kernels/compose_elf.py`'s pieces.

    source .plans/bert/iron_env.sh   # aiecc and aiebu-asm on PATH
    python npu_offload/gemm_rtp/compose_bert_elf.py --design <dir>/gemm_rtp --attention <dir> --out <dir>

The output directory is also a valid attention directory (its attention.json, final.xclbin and
insts.bin are copied), plus full.elf and full.json. The NPUE worker uses the ELF when it finds it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "open_kernels"))
import compose_elf as ce  # noqa: E402

CACHE = Path.home() / ".npu" / "cache"


def streams(design: Path, attention: Path) -> dict[tuple[str, str], Path]:
    meta = json.loads((design / "design.json").read_text(encoding="utf-8"))
    out = {}
    for s in meta.get("streams") or meta["stream_meta"]:
        prj = CACHE / s["src"]
        if not (prj / "aie.mlir").is_file():
            raise SystemExit(f"{prj}: the build of {s['op']}@b{s['batch']} is not in the IRON cache")
        out[("gemm", f"{s['op']}_b{s['batch']}")] = prj
    out[("fa", "attn")] = attention / "final.prj"
    if not (out[("fa", "attn")] / "aie.mlir").is_file():
        raise SystemExit(f"{attention}/final.prj/aie.mlir is missing")
    return out


def length_kernels(code: bytes, marker: int, capacity: int, directory: Path) -> list[dict]:
    # Control code inside an ELF cannot be patched per request, so each valid length gets its own head.
    words = [int(i) for i in np.nonzero(np.frombuffer(code, np.uint32) == marker)[0]]
    head, tail = ce.split_valid_len(code, words)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "attn.bin").write_bytes(tail)
    out = [{"TXN_ctrl_code_file": str((directory / "attn.bin").resolve()), "id": "attn"}]
    hw = np.frombuffer(head, np.uint32).copy()
    at = [(op[1] + ce.WRITE32_VALUE) // 4 for op in ce.txn_ops(head)]
    for n in range(1, capacity + 1):
        hw[at] = n
        f = directory / f"attn_vl{n}.bin"
        f.write_bytes(hw.tobytes())
        out.append({"TXN_ctrl_code_file": str(f.resolve()), "id": f"attn_vl{n}"})
    return out


def build(design: Path, attention: Path, out_dir: Path, jobs: int = 6) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("attention.json", "final.xclbin", "insts.bin"):
        shutil.copy2(attention / name, out_dir / name)
    out = out_dir / "full.elf"
    prjs = streams(design, attention)
    sets = ["gemm", "fa"]
    first = {s: next(n for (k, n) in prjs if k == s) for s in sets}
    work = out_dir / "build"
    cfg_text = ce.module_text([ce.device_text(prjs[(s, first[s])], s, first[s]) for s in sets], sets)
    cfg_objs = list({o.name: o for s in sets for o in ce._objs(prjs[(s, first[s])])}.values())

    def one(key):
        s, n = key
        return key, ce._aiecc(work / s / n, ce.module_text([ce.device_text(prjs[key], s, n)], [s]),
                              ce._objs(prjs[key]))

    with ThreadPoolExecutor(jobs) as ex:
        cfg_f = ex.submit(ce._aiecc, work / "_config", cfg_text, cfg_objs)
        built = dict(ex.map(one, prjs))
        cfg_prj = cfg_f.result()

    cfg = json.loads((cfg_prj / "full_elf_config.json").read_text())
    kernels = {k["name"]: k for k in cfg["xrt-kernels"]}
    pdis = kernels["main"]["PDIs"]
    empties = tuple(sorted(p["id"] for p in pdis if Path(p["PDI_file"]).stem.startswith("empty")))
    if len(empties) != 2:
        raise SystemExit(f"the configuration build has {len(empties)} empty devices, expected 2")
    cfg_dir = work / "cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_inst = []
    for s in sets:
        a, b = ce.cfg_variants((cfg_prj / f"npu_insts_full_elf_main_cfg_{s}.bin").read_bytes(), empties)
        for name, code in ((f"cfg_{s}_a", a), (f"cfg_{s}_b", b)):
            f = cfg_dir / f"{name}.bin"
            f.write_bytes(code)
            cfg_inst.append({"TXN_ctrl_code_file": str(f.resolve()), "id": name})
    out_kernels = [{"name": "main", "PDIs": pdis, "arguments": kernels["main"]["arguments"], "instance": cfg_inst}]
    attn = json.loads((attention / "attention.json").read_text(encoding="utf-8"))
    capacity, marker = int(attn["sequence"]), int(attn["length_marker"])
    for s in sets:
        names = [n for (k, n) in prjs if k == s]
        inst = [{"TXN_ctrl_code_file": str((built[(s, n)] / f"npu_insts_full_elf_{s}_{n}.bin").resolve()), "id": n}
                for n in names if s != "fa"]
        if s == "fa":
            inst += length_kernels((built[("fa", "attn")] / "npu_insts_full_elf_fa_attn.bin").read_bytes(),
                                   marker, capacity, work / "vl")
        n_args = max(ce.arg_count(prjs[(s, n)]) for n in names)
        out_kernels.append({"name": s, "PDIs": pdis, "instance": inst,
                            "arguments": [{"name": f"arg_{i}", "offset": hex(8 * i), "type": "char *"}
                                          for i in range(n_args)]})
    cfg_json = work / "full_elf_config.json"
    cfg_json.write_text(json.dumps({"xrt-kernels": out_kernels}, indent=2))
    r = subprocess.run(["aiebu-asm", "-t", "aie2_config", "-j", str(cfg_json), "-o", str(out)],
                       capture_output=True, text=True)
    if r.returncode or not out.is_file():
        raise SystemExit(f"aiebu-asm failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    meta = {"elf": out.name, "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "design": str(design), "attention": str(attention),
            "kernels": {s: [n for (k, n) in prjs if k == s] for s in sets}, "attention_capacity": capacity,
            "valid_length_head": "fa:attn_vl{n}",
            "cfg": {s: [f"main:cfg_{s}_a", f"main:cfg_{s}_b"] for s in sets}}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--design", type=Path, required=True, help="a gemm_rtp design directory")
    ap.add_argument("--attention", type=Path, required=True, help="an exported attention directory with final.prj")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    meta = build(a.design.resolve(), a.attention.resolve(), a.out.resolve(), a.jobs)
    print(json.dumps({k: meta[k] for k in ("elf", "sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

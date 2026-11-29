"""Build the fused-BERT weight-stream probe into build_probe_L<layers>_E<elems>/ (2026-11-29).

    source .plans/bert/iron_env.sh      # or any mlir-aie 1.4.2 + Peano env
    BERT_FUSED_LAYERS=6 BERT_FUSED_ELEMS=222 python open_kernels/designs/bert_fused/build_probe.py
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    packager = os.environ.get('AIE_XCLBINUTIL') or shutil.which('xclbinutil')
    if not packager:
        raise RuntimeError('Set AIE_XCLBINUTIL or put xclbinutil on PATH')
    os.environ['AIE_XCLBINUTIL'] = str(packager)
    import aie.iron as iron
    from aie.iron.device import from_name
    iron.set_current_device(from_name('npu2', n_cols=8))
    import stream_probe as sp
    out = ROOT / f'build_probe_L{sp.LAYERS}_E{sp.ELEMS}'
    out.mkdir(exist_ok=True)
    start = time.perf_counter()
    sp.DESIGN.specialize(**sp.SPECIALIZE).compile(xclbin_path=str(out / 'final.xclbin'),
                                                  inst_path=str(out / 'insts.bin'))
    report = {'layers': sp.LAYERS, 'elements_per_layer': sp.ELEMS, 'element_bytes': sp.ESZ,
              'weight_bytes': sp.LAYERS * sp.ELEMS * sp.ESZ, 'kv_bytes': 2 * 12 * 4 * 4096,
              'x_bytes': 256 * 384 * 4, 'out_bytes': 2 * sp.NC * sp.NR * sp.OSZ,
              'build_seconds': time.perf_counter() - start}
    (out / 'build.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()

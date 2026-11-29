"""Run the fused BERT encoder on the XDNA2 NPU through pyxrt (2026-11-29): the development host.

    npu = BertNpu(build_dir, packed_dir)            # build.py's folder, pack.py's folder
    states = npu.dispatch(x, seg)                   # [256, 384] embedding sums, [256] segment IDs
    vectors, states = npu.encode([ids, ...])        # texts of at most 256 tokens in all

Needs the IRON environment (pyxrt). The production host is the embedding worker.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent.parent / 'harness'))
from bert_ref import ELEMENT, TOKENS, Model, layout, pack_states, pool, unpack_out  # noqa: E402


class BertNpu:
    def __init__(self, build, packed, model=None):
        from npu_host import COMPLETED, Npu, Stream
        self.completed = COMPLETED
        build, packed = Path(build), Path(packed)
        self.meta = json.loads((build / 'build.json').read_text())
        self.model = model or Model.load(packed)
        self.npu = Npu()
        kernels = self.npu.kernel_set('bert_fused', build)
        self.stream = Stream(kernels, 'encoder', build / 'insts.bin')
        m = self.meta
        self.weights = self.npu.buf('weights', m['weight_bytes'])
        self.mask = self.npu.buf('mask', ELEMENT)
        self.x = self.npu.buf('x', m['x_bytes'])
        self.kv = self.npu.buf('kv', m['kv_bytes'])
        self.out = self.npu.buf('out', m['out_bytes'])
        stream = np.fromfile(packed / 'weights.bin', np.uint8, m['weight_bytes'])
        if stream.size != m['weight_bytes']:
            raise ValueError('weights.bin is shorter than the build needs')
        self.weights.write(stream)
        self.mask.zero()
        self.kv.zero()

    def dispatch(self, x, seg):
        """Input states [256, 384] and segment IDs [256] -> final states [256, 384], and the run's milliseconds."""
        import time
        self.mask.write(np.asarray(seg, np.int32))
        self.x.write(pack_states(np.asarray(x, np.float32)))
        start = time.perf_counter()
        state = self.stream.start(self.weights.bo, self.mask.bo, self.x.bo, self.kv.bo, self.out.bo).wait()
        self.ms = 1000 * (time.perf_counter() - start)
        if state != self.completed:
            raise RuntimeError(f'incomplete dispatch: {state}')
        return unpack_out(self.out.read(np.uint8)).copy()

    def encode(self, texts, cls=False):
        x, seg, spans = layout(self.model, texts)
        final = self.dispatch(x, seg)
        return pool(final, spans, cls), final

"""CPU model of the fused BERT encoder's arithmetic, its weight packer and its buffer layouts (2026-11-29).

    model = Model.from_gguf('model.gguf')          # needs the gguf package
    model.save('packed/')                           # weights.bin (the NPU's weight stream), model.npz
    model = Model.load('packed/')
    vectors, states = model.encode([ids, ...])      # one dispatch: texts of at most 256 tokens in all

The model follows bert_fused.h step by step: 16-bit activation codes per token (two int8 digits), int8
weights with one bf16 scale per output row, bfp16 attention operands, the erf GELU table. The integer
steps (quant, the projections' sums) are exact twins of the kernels; the float steps differ from the
cores in the last bits. NumPy only, so the device runner can import the layouts.
"""
from pathlib import Path

import numpy as np

F32 = np.float32
D, HEADS, DH, FFN = 384, 12, 32, 1536
TOKENS, CORES, ROWS = 256, 32, 8
PACKET, ELEMENT = 4096, 8192
OUT = 12 * 576                 # a core's output packet (bert_design.OSZ)
SCORE_LOG2 = F32(.1767766952966369 * 1.4426950408889634)

GGUF_TOP = {
    'token_embd.weight': 'word', 'position_embd.weight': 'position', 'token_types.weight': 'type',
    'token_embd_norm.weight': 'norm.weight', 'token_embd_norm.bias': 'norm.bias',
}
GGUF_LAYER = {'attn_q': 'q', 'attn_k': 'k', 'attn_v': 'v', 'attn_output': 'o', 'attn_output_norm': 'norm1',
              'ffn_up': 'up', 'ffn_down': 'down', 'layer_output_norm': 'norm2'}


def bf16_bits(v):
    """bf16 bit patterns of fp32 values, rounded to nearest even."""
    u = np.asarray(v, F32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16(v):
    return (bf16_bits(v).astype(np.uint32) << 16).view(F32)


def bfp(v):
    """bf16 -> bfp16ebs8 and back: blocks of 8 along the last axis share an exponent, int8 mantissas
    (the cores' converter: a mantissa that rounds out of int8 raises the block's exponent)."""
    v = bf16(v)
    b = v.reshape(-1, 8).astype(np.float64)
    m = np.abs(b).max(1, keepdims=True)
    q = np.exp2(np.floor(np.log2(np.where(m > 0, m, 1.0))) - 6)
    r = np.rint(b / q)
    q = np.where(((r > 127) | (r < -128)).any(1, keepdims=True), q * 2, q)
    return (np.clip(np.rint(b / q), -128, 127) * q).astype(F32).reshape(v.shape)


def quantize_rows(w):
    """[N, K] fp32 -> int8 codes [N, K] and bf16-exact row scales [N]: w ~ codes * scale. A row's sum of
    |codes| stays under 2^15, so the cores' sums of 128 * |code| fit the float conversion (project)."""
    w = np.asarray(w, F32)
    top = np.abs(w).max(1)
    scale = np.where(top > 0, top / 127, 1).astype(F32)
    bits = bf16_bits(scale).astype(np.uint32)
    bits += ((bits << 16).view(F32) < scale)          # round up: codes stay within 127
    while True:
        scale = (bits << 16).view(F32)
        codes = np.rint(w / scale[:, None])
        over = np.abs(codes).sum(1) >= 1 << 15
        if not over.any():
            assert np.abs(codes).max() <= 127
            return codes.astype(np.int8), scale
        bits[over] += 1


def quant16(v):
    """bert_fused.h quant: per token (row) hi and lo digits [T, D] and the scale exponent e [T]."""
    v = np.asarray(v, F32)
    bits = np.maximum(np.abs(v).max(1).view(np.int32), 0x3727c5ac)
    e = (bits >> 23) - 141 + ((bits & 0x7fffff) > 0x7e0000)
    magic = ((e + 150) * (1 << 23) + 0x400000).astype(np.int32)
    c = (v + magic.view(F32)[:, None]).astype(F32).view(np.int32) - magic[:, None]
    hi = np.clip(np.rint(c / 256), -128, 127).astype(np.int32)
    lo = np.clip(c - 256 * hi, -128, 127)
    return hi, lo, e


def gelu_pieces():
    import gelu_lut
    slopes, offsets, _ = gelu_lut.pieces()
    return np.asarray(slopes, F32), np.asarray(offsets, F32)


GROUPS = FFN // D
PROJECTIONS = ('q', 'k', 'v', 'o') + tuple(f'{n}{g}' for g in range(GROUPS) for n in ('up', 'down'))


class Linear:
    """A [384, 384] projection: int8 codes, a bf16 scale per output row, an fp32 bias."""

    def __init__(self, codes, scale, bias):
        self.codes, self.scale, self.bias = codes, scale, np.asarray(bias, F32)

    @classmethod
    def quantize(cls, weight, bias):
        return cls(*quantize_rows(weight), bias)

    def __call__(self, hi, lo, e):
        """The projection of quant16's codes, [T, N] fp32 (bert_fused.h project)."""
        w = self.codes.astype(np.int64).T
        ah, al = hi.astype(np.int64) @ w, lo.astype(np.int64) @ w
        assert max(np.abs(ah).max(), np.abs(al).max()) < 1 << 22
        s = np.ldexp(F32(1), e)[:, None].astype(F32)
        u = ((ah * (s * F32(256))).astype(F32) + (al * s).astype(F32)).astype(F32)
        uh = bf16(u)
        ul = bf16((u - uh).astype(F32))
        return (((self.bias + uh * self.scale).astype(F32)) + ul * self.scale).astype(F32)


class Model:
    def __init__(self, tensors):
        """tensors: fp32 arrays by name: word, position, type, norm.weight/bias, and per layer i
        'i.q.weight', 'i.q.bias', ... k, v, o, up, down, 'i.norm1.weight', ... norm2; or, from load(), the
        quantized projections 'i.q.codes', 'i.q.scale', 'i.q.bias', ... (PROJECTIONS)."""
        self.t = t = dict(tensors)
        self.layers = 1 + max(int(k.split('.')[0]) for k in t if k[0].isdigit())
        assert t['word'].shape[1] == D
        self.lin = []
        for i in range(self.layers):
            if f'{i}.q.codes' in t:
                row = {n: Linear(*(t.pop(f'{i}.{n}.{part}') for part in ('codes', 'scale', 'bias'))) for n in PROJECTIONS}
            else:
                row = {n: Linear.quantize(t.pop(f'{i}.{n}.weight'), t.pop(f'{i}.{n}.bias')) for n in ('q', 'k', 'v', 'o')}
                up, down = t.pop(f'{i}.up.weight'), t.pop(f'{i}.down.weight')
                up_bias, down_bias = t.pop(f'{i}.up.bias'), t.pop(f'{i}.down.bias')
                assert up.shape == (FFN, D) and down.shape == (D, FFN)
                for g in range(GROUPS):
                    # An FFN group: 384 up channels and their down columns, with row scales of their own.
                    part = slice(g * D, (g + 1) * D)
                    row[f'up{g}'] = Linear.quantize(up[part], up_bias[part])
                    row[f'down{g}'] = Linear.quantize(down[:, part], down_bias if g == 0 else np.zeros(D, F32))
            self.lin.append(row)
        self.gelu = gelu_pieces()

    @classmethod
    def from_gguf(cls, path):
        import gguf
        reader = gguf.GGUFReader(str(path))
        src = {t.name: t for t in reader.tensors}
        names = dict(GGUF_TOP)
        layers = 1 + max(int(n.split('.')[1]) for n in src if n.startswith('blk.'))
        for i in range(layers):
            names.update((f'blk.{i}.{a}.{p}', f'{i}.{b}.{p}') for a, b in GGUF_LAYER.items() for p in ('weight', 'bias'))
        out = {}
        for name, key in names.items():
            t = src[name]
            if t.tensor_type.name not in ('Q8_0', 'F16', 'F32'):
                raise ValueError(f'unsupported tensor type for {name}')
            out[key] = gguf.dequantize(t.data, t.tensor_type).reshape(tuple(reversed(t.shape))).astype(F32)
        return cls(out)

    @classmethod
    def load(cls, directory):
        with np.load(Path(directory) / 'model.npz') as z:
            return cls({k: z[k] for k in z.files})

    def save(self, directory):
        """weights.bin: the NPU's weight stream. model.npz: the tables, norms and quantized projections."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.weight_stream().tofile(directory / 'weights.bin')
        t = dict(self.t)
        for i, row in enumerate(self.lin):
            for n, lin in row.items():
                t[f'{i}.{n}.codes'], t[f'{i}.{n}.scale'], t[f'{i}.{n}.bias'] = lin.codes, lin.scale, lin.bias
        np.savez(directory / 'model.npz', **t)

    # The weight stream.

    @staticmethod
    def parameter_packet(weight, bias):
        """A LayerNorm packet: gamma as bf16 hi/lo halves ([384] each at bytes 0 and 768), beta fp32 at
        byte 2048 (bert_fused.h norm_out)."""
        g = np.asarray(weight, F32)
        gh = bf16_bits(g)
        gl = bf16_bits(g - (gh.astype(np.uint32) << 16).view(F32))
        p = np.zeros(PACKET // 4, F32)
        p[512:512 + D] = bias
        u = p.view(np.uint16)
        u[:D], u[D:2 * D] = gh, gl
        return p.view(np.uint8)

    @staticmethod
    def weight_packets(codes, scale, bias):
        """48 packets of a [384, 384] projection: 8 output channels each, bytes [k/8][k%8][n], then at
        3072 the bias (fp32) and at 3328 the row scale (bf16), each repeated for the 8 token rows."""
        assert codes.shape == (D, D)
        out = np.zeros((D // 8, PACKET), np.uint8)
        out[:, :3072] = codes.reshape(D // 8, 8, D // 8, 8).transpose(0, 2, 3, 1).reshape(D // 8, 3072).view(np.uint8)
        out[:, 3072:3328] = np.tile(np.asarray(bias, F32).reshape(D // 8, 1, 8), (1, 8, 1)).reshape(D // 8, 64).view(np.uint8)
        out[:, 3328:3456] = np.tile(bf16_bits(scale).reshape(D // 8, 1, 8), (1, 8, 1)).reshape(D // 8, 64).view(np.uint8)
        return out

    def weight_stream(self):
        """The input LayerNorm's element, then per layer 290 elements of 8192 bytes in consumption order
        (bf_step): K, V, Q, O, the first LayerNorm, four FFN groups (384 up channels, then their down
        columns; the down bias rides the first group), the second LayerNorm. A LayerNorm packet has an
        element of its own."""
        pad = np.zeros(PACKET, np.uint8)
        norm = lambda name: [self.parameter_packet(self.t[name + '.weight'], self.t[name + '.bias']), pad]
        parts = norm('norm')
        for i, lin in enumerate(self.lin):
            order = ('k', 'v', 'q', 'o', None) + PROJECTIONS[4:]
            for n in order:
                parts += norm(f'{i}.norm1') if n is None else [self.weight_packets(lin[n].codes, lin[n].scale, lin[n].bias)]
            parts += norm(f'{i}.norm2')
        return np.concatenate([p.reshape(-1) for p in parts])

    # The arithmetic.

    def embed(self, ids, positions):
        return (self.t['word'][ids] + self.t['position'][positions] + self.t['type'][0]).astype(F32)

    @staticmethod
    def norm(x, weight, bias):
        x = x.astype(np.float64)
        m = x.mean(1, keepdims=True)
        v = ((x - m) ** 2).mean(1, keepdims=True)
        return ((x - m) / np.sqrt(v + 1e-12) * weight + bias).astype(F32)

    def gelu_table(self, y):
        slopes, offsets = self.gelu
        x = bf16(y)
        i = np.clip(np.floor(x.astype(np.float64) * 8).astype(np.int64) + 64, 0, 127)
        return bf16((offsets[i] + slopes[i] * x).astype(F32))

    @staticmethod
    def exp2(x):
        """bert_fused.h exp2_64 without its saturation: 2^round(x) times a cubic in the bf16 fraction."""
        r = np.rint(x)
        f = bf16((x - r).astype(F32)).astype(np.float64)
        return np.exp2(r) * (1 + 0.69328289 * f + f * f * (0.24221029 + 0.05500855 * f))

    def attention(self, q, k, v, seg):
        """q bf16, k and v fp32, [256, 384]; seg [256]. Returns the heads' outputs, bf16 [256, 384]."""
        allowed = (seg[:, None] == seg[None, :]) & (seg[None, :] != 0)
        bias = np.where(allowed, 0.0, -1000.0)
        out = np.zeros((TOKENS, D), F32)
        for h in range(HEADS):
            sl = slice(h * DH, (h + 1) * DH)
            kh = bf16(SCORE_LOG2)
            qs = bfp((q[:, sl] * kh).astype(F32) + q[:, sl] * bf16(SCORE_LOG2 - kh))
            kb = bfp(k[:, sl])                                              # blocks: a token's 8 dims
            vb = bfp(v[:, sl].reshape(CORES, ROWS, DH).transpose(0, 2, 1))  # blocks: a core's 8 tokens of a dim
            vb = vb.transpose(0, 2, 1).reshape(TOKENS, DH)
            s = (qs.astype(np.float64) @ kb.T.astype(np.float64) + bias).astype(F32)
            p = bfp(self.exp2(s - np.rint(s.max(1, keepdims=True))).astype(F32)).astype(np.float64)   # blocks: a core's 8 keys
            out[:, sl] = (p @ vb.astype(np.float64)) / np.maximum(p.sum(1, keepdims=True), 1e-20)
        return bf16(out)

    def layer(self, i, x, seg):
        t, lin = self.t, self.lin[i]
        code = quant16(x)
        q, k, v = bf16(lin['q'](*code)), lin['k'](*code), lin['v'](*code)
        a = self.attention(q, k, v, seg)
        x = self.norm(x + lin['o'](*quant16(a)), t[f'{i}.norm1.weight'], t[f'{i}.norm1.bias'])
        code = quant16(x)
        y = x
        for g in range(GROUPS):
            hidden = self.gelu_table(lin[f'up{g}'](*code))
            y = (y + lin[f'down{g}'](*quant16(hidden))).astype(F32)
        return self.norm(y, t[f'{i}.norm2.weight'], t[f'{i}.norm2.bias'])

    def states(self, x, seg, layers=None):
        """A dispatch: input states [256, 384] (the embedding sums) and segment IDs -> final states."""
        x = self.norm(x, self.t['norm.weight'], self.t['norm.bias'])
        for i in range(self.layers if layers is None else layers):
            x = self.layer(i, x, seg)
        return x

    def encode(self, texts, layers=None, cls=False):
        """texts: token-id lists, at most 256 tokens together. Returns unit vectors [n, 384] and the
        dispatch's final states [256, 384]."""
        x, seg, spans = layout(self, texts)
        final = self.states(x, seg, layers)
        return pool(final, spans, cls), final


def layout(model, texts):
    """One dispatch's input states [256, 384], segment IDs [256] and (start, end) spans, as the worker
    lays texts out: each text starts on a core, and the spare rows of its last core are a segment of
    their own (zero states), so a text's vector does not depend on its place or its neighbours."""
    x, seg, spans, at = np.zeros((TOKENS, D), F32), np.zeros(TOKENS, np.int32), [], 0
    for n, ids in enumerate(texts):
        end = at + len(ids)
        if end > TOKENS:
            raise ValueError('the texts exceed one 256-token dispatch')
        x[at:end] = model.embed(np.asarray(ids), np.arange(len(ids)))
        seg[at:end] = 2 * n + 1
        spans.append((at, end))
        at = -(-end // ROWS) * ROWS
        seg[end:at] = 2 * n + 2
    return x, seg, spans


def pool(states, spans, cls=False):
    """Unit vectors: each span's mean state, or its first (CLS) state."""
    v = np.stack([states[a:a + 1 if cls else b].astype(np.float64).mean(0) for a, b in spans])
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(F32)


def pack_states(x):
    """[256, 384] fp32 -> the cores' layout, [core][k/8][token][8] (bf_pre)."""
    return np.ascontiguousarray(x.reshape(CORES, ROWS, D // 8, 8).transpose(0, 2, 1, 3))


def unpack_out(raw):
    """The output buffer ([half][column][row][OUT] bytes) -> final states [256, 384]."""
    t = np.frombuffer(raw, F32).reshape(2, CORES, OUT // 4)[:, :, :4 * D].reshape(2, CORES, 4, D)
    return t.transpose(1, 0, 2, 3).reshape(TOKENS, D)

"""The fused BERT encoder's packer and CPU model keep the invariants the kernels rely on."""
# Traces: OPEN-BERT-FUSED
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip('ml_dtypes')
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'open_kernels' / 'designs' / 'bert_fused'))
import bert_ref as R  # noqa: E402


def bf16_exact(v):
    return np.all(np.asarray(v, np.float32).view(np.uint32) & 0xFFFF == 0)


def test_row_scales_are_bf16_and_codes_fit_the_float_conversion():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((16, 384)).astype(np.float32) * np.logspace(-3, 1, 16, dtype=np.float32)[:, None]
    w[3] = 0.25            # a flat row: 127 * 384 would overflow the sum bound
    w[5] = 0
    codes, scale = R.quantize_rows(w)
    assert codes.dtype == np.int8 and np.abs(codes.astype(int)).max() <= 127
    assert bf16_exact(scale)
    assert np.abs(codes.astype(np.int64)).sum(1).max() < 1 << 15
    assert np.all(np.abs(codes * scale[:, None] - w).max(1) <= scale / 2 * 1.0001)
    assert not codes[5].any()
    assert np.abs(codes[0]).max() == 127 or np.abs(codes[0]).max() == 126


def test_activation_codes_are_two_int8_digits_of_a_rounded_16_bit_code():
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((64, 384)) * np.logspace(-4, 3, 64)[:, None]).astype(np.float32)
    x[7] = 0
    hi, lo, e = R.quant16(x)
    assert np.abs(hi).max() <= 127 and lo.min() >= -128 and lo.max() <= 127
    code = 256 * hi + lo
    exact = x.astype(np.float64) / np.exp2(e.astype(np.float64))[:, None]
    assert np.abs(code - exact).max() <= 1.5          # half a step, plus one for a saturated tie
    assert (np.abs(code - exact) <= 0.5).mean() > 0.99
    top = np.abs(code).max(1)
    assert top[np.arange(64) != 7].min() >= 16384 and top.max() <= 32512


def test_projection_matches_the_quantized_operands_in_float64():
    rng = np.random.default_rng(2)
    lin = R.Linear.quantize(rng.standard_normal((384, 384)).astype(np.float32) * 0.05,
                            rng.standard_normal(384).astype(np.float32))
    x = rng.standard_normal((8, 384)).astype(np.float32)
    hi, lo, e = R.quant16(x)
    want = ((256 * hi + lo) * np.exp2(e.astype(np.float64))[:, None]) @ (lin.codes * lin.scale[:, None].astype(np.float64)).T + lin.bias
    got = lin(hi, lo, e)
    assert np.abs(got - want).max() <= 2e-4 * np.abs(want).max()


def test_weight_packet_layout():
    rng = np.random.default_rng(3)
    codes = rng.integers(-127, 128, (384, 384)).astype(np.int8)
    scale = R.bf16(rng.uniform(0.001, 0.01, 384).astype(np.float32))
    bias = rng.standard_normal(384).astype(np.float32)
    packets = R.Model.weight_packets(codes, scale, bias)
    assert packets.shape == (48, 1, 4096)
    packets = packets[:, 0]
    for p, kb, k, n in ((0, 0, 0, 0), (5, 47, 7, 7), (47, 13, 2, 6)):
        assert packets[p, kb * 64 + k * 8 + n].view(np.int8) == codes[8 * p + n, 8 * kb + k]
    assert np.array_equal(packets[9, 3072:3328].view(np.float32).reshape(8, 8), np.tile(bias[72:80], (8, 1)))
    assert np.array_equal(packets[9, 3328:3456].view(np.uint16).reshape(8, 8), np.tile(R.bf16_bits(scale[72:80]), (8, 1)))
    assert not packets[:, 3456:].any()


def test_bfp16_blocks_share_an_exponent_and_keep_int8_mantissas():
    v = np.array([[1.0, -0.5, 0.003, 100.0, 0, 7.5, -99.9, 12.0]], np.float32)
    out = R.bfp(v)
    step = 2.0 ** (6 - 6)                       # the block maximum 100 has exponent 6
    assert np.allclose(out / step, np.rint(out / step))
    assert np.abs(out / step).max() <= 128 and out[0, 2] == 0
    assert np.abs(out - v).max() <= step / 2 + 1e-6


class Tables:
    """Stands in for a model in layout(): the embedding sum of a token is its ID in every channel."""

    @staticmethod
    def embed(ids, positions):
        return np.repeat(ids.astype(np.float32)[:, None], R.D, 1)


def test_layout_puts_each_text_on_whole_cores_with_its_spare_rows_in_their_own_segment():
    x, seg, spans = R.layout(Tables, [list(range(1, 14)), list(range(1, 9)), list(range(1, 4))])
    assert spans == [(0, 13), (16, 24), (24, 27)]
    assert seg[:13].tolist() == [1] * 13 and seg[13:16].tolist() == [2] * 3
    assert seg[16:24].tolist() == [3] * 8 and seg[24:27].tolist() == [5] * 3 and seg[27:32].tolist() == [6] * 5
    assert not seg[32:].any() and not x[13:16].any() and x[16, 0] == 1
    with pytest.raises(ValueError):
        R.layout(Tables, [list(range(200)), list(range(60))])


def test_states_layout_round_trip():
    x = np.arange(R.TOKENS * R.D, dtype=np.float32).reshape(R.TOKENS, R.D)
    packed = R.pack_states(x)
    assert packed.shape == (32, 48, 8, 8) and packed[3, 5, 2, 7] == x[26, 47]
    out = np.zeros((2, 32, R.OUT // 4), np.float32)
    out[:, :, :1536] = x.reshape(32, 2, 4, R.D).transpose(1, 0, 2, 3).reshape(2, 32, 1536)
    assert np.array_equal(R.unpack_out(out.tobytes()), x)


def test_wide_weight_packet_is_an_element_pair():
    rng = np.random.default_rng(4)
    codes = rng.integers(-127, 128, (768, 768)).astype(np.int8)
    scale = R.bf16(rng.uniform(0.001, 0.01, 768).astype(np.float32))
    bias = rng.standard_normal(768).astype(np.float32)
    packets = R.Model.weight_packets(codes, scale, bias)
    assert packets.shape == (96, 2, 4096)
    for p, kb, k, n in ((0, 0, 0, 0), (7, 63, 7, 7), (95, 64, 0, 3), (40, 95, 5, 6)):
        element, at = (0, kb * 64) if kb < 64 else (1, (kb - 64) * 64)
        assert packets[p, element, at + k * 8 + n].view(np.int8) == codes[8 * p + n, 8 * kb + k]
    assert np.array_equal(packets[9, 1, 3072:3328].view(np.float32).reshape(8, 8), np.tile(bias[72:80], (8, 1)))
    assert np.array_equal(packets[9, 1, 3328:3456].view(np.uint16).reshape(8, 8), np.tile(R.bf16_bits(scale[72:80]), (8, 1)))
    assert not packets[:, 1, 2048:3072].any() and not packets[:, 1, 3456:].any()


def test_wide_states_layout_round_trip():
    g = R.WIDE
    x = np.arange(g.tokens * g.d, dtype=np.float32).reshape(g.tokens, g.d)
    cores = R.pack_states(x).reshape(g.cores, -1).view(np.uint8)
    out = np.zeros((2, g.cores, g.out), np.uint8)
    out[0] = cores[:, :g.out]
    out[1, :, :cores.shape[1] - g.out] = cores[:, g.out:]
    assert np.array_equal(R.unpack_wide_out(out.tobytes()), x)

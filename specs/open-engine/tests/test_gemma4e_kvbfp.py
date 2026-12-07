# Traces: OPEN-GEMMA4E-KVBFP (canonical spec: specs/open-engine/spec.md)
"""The 8-bit global KV cache of Gemma 4 E2B / E4B (designs/attn/kvbfp.py): record, block tiling, arithmetic."""
from __future__ import annotations

import numpy as np

from designs.attn import kvbfp as KB
from designs.bfp_cvt import bfp16_host as BH

HD = 512


def rows(seed, t, hd=HD, spread=1.0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((t, hd)) * np.exp(rng.standard_normal(hd) * spread)
    return (x / np.sqrt((x * x).mean(-1, keepdims=True))).astype(np.float32)


def test_block_8_quantization_is_the_npu_conversion():
    x = rows(1, 16, 64)
    bits = KB._bf16_bits(x).astype(np.uint16)
    hw = BH.bf16_to_bfp16_v64(bits).reshape(16, 8, 9)
    m, e = KB.quant_bits(bits.astype(np.int64), 8)
    assert np.array_equal(hw[:, :, 0], e)
    assert np.array_equal(hw[:, :, 1:].reshape(16, 64).view(np.int8), m)


def test_record_holds_row_exponents_and_round_trips_within_half_a_step():
    k, v = rows(2, 9), rows(3, 9, spread=0.3)
    rec = KB.record(k, v)
    assert rec.shape == (9, 2 * HD + 16) and not rec[:, HD + 2:HD + 8].any() and not rec[:, -8:].any()
    K, V = KB.kv(rec)
    for x, X, E in ((k, K, rec[:, HD]), (v, V, rec[:, HD + 1])):
        step = np.exp2(E.astype(np.float64) - KB.E0)[:, None]
        assert (np.abs(X - x) <= step * 0.5 + np.abs(x) * 2.0 ** -8).all()
        assert (np.abs(X).max(axis=1) >= 64 * step[:, 0]).all()      # the exponent is the row's own, not larger


def test_record_takes_bf16_bits_as_given():
    k, v = rows(4, 3), rows(5, 3)
    kb, vb = (KB._bf16_bits(a).astype(np.uint16) for a in (k, v))
    assert np.array_equal(KB.record(kb, vb), KB.record(k, v))


def test_the_block_puts_each_8x8_operand_in_one_64_byte_chunk():
    recs = KB.record(rows(6, 8), rows(7, 8))
    blk = KB.block(recs)
    assert blk.size == KB.block_bytes(HD) == 8 * recs.shape[1]
    r = HD + 8
    for c in (0, 17, HD // 8):
        k_tile = blk[64 * c:64 * c + 64].reshape(8, 8)
        v_tile = blk[8 * r + 64 * c:8 * r + 64 * c + 64].reshape(8, 8)
        assert np.array_equal(k_tile, recs[:, 8 * c:8 * c + 8])
        assert np.array_equal(v_tile, recs[:, r + 8 * c:r + 8 * c + 8])
    assert np.array_equal(blk[64 * (HD // 8):64 * (HD // 8) + 64].reshape(8, 8)[:, :2], recs[:, HD:HD + 2])
    assert np.array_equal(KB.unblock(blk, HD), recs)


def test_a_cache_pads_its_last_block_with_zero_records():
    recs = KB.record(rows(8, 11), rows(9, 11))
    c = KB.cache(recs)
    assert c.size == 2 * KB.block_bytes(HD)
    tail = KB.unblock(c[KB.block_bytes(HD):], HD)
    assert np.array_equal(tail[:3], recs[8:]) and not tail[3:].any()


def test_the_scorer_arithmetic_stays_close_to_exact_attention():
    rng = np.random.default_rng(10)
    k, v = rows(11, 2048), rows(12, 2048, spread=0.5)
    basis = rng.standard_normal((16, HD))
    k = (k + rng.standard_normal((2048, 16)) @ basis * 0.05).astype(np.float32)
    q = (rng.standard_normal((2, 16)) @ basis * 0.4).astype(np.float32)
    out = KB.attend(q, KB.record(k, v))
    ex = KB.attend_exact(q, k, v)
    cos = (out * ex).sum(1) / np.linalg.norm(out, axis=1) / np.linalg.norm(ex, axis=1)
    assert cos.min() > 0.9995

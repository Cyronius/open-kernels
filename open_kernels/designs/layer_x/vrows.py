"""Two-row helpers shared by the verify images vlx.py and vax.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from aie.iron import ExternalFunction, TaskGroup
from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorAccessPattern

import xcommon as X
from ironutil import Pipeline
from recipes.qwen36moe import tab_bytes

NR = 2                                        # token rows a pass
YB = X.BAND_ROWS * 4
DOWN_K = 3072 if X.KIND == "dense" and X.FF in (9216, 12288) else 0


def verifier_types():
    t = X.types()
    if DOWN_K:
        width = max(X.HID, X.R.attn.O_K if X.R.attn else 0, X.R.linear.OUT_K if X.R.linear else 0, DOWN_K)
        t["tab"] = np.ndarray[(tab_bytes(width),), np.dtype[np.uint8]]
        t["down"] = np.ndarray[(X.FFN.DOWN_PC * NR * X.BAND_ROWS,), np.dtype[np.float32]]
    return t


def wide_down_kernels(t, inc):
    if not DOWN_K:
        return []
    assert not X.Q8 and X.PER_CALL == 1 and X.FF % DOWN_K == 0
    p = t["down"]
    i32 = np.int32
    tile_source = str(Path(__file__).with_name("verify_down.cc"))
    emit_source = str(Path(__file__).with_name("verify_down_emit.cc"))
    flags = [*X.OS, "-DGEMV_PER_CALL=1", f"-DVERIFY_DOWN_K={DOWN_K}",
             f"-DVERIFY_DOWN_SEGMENTS={X.FF // DOWN_K}"]
    return [ExternalFunction("verify_down_tile", source_file=tile_source, include_dirs=inc, compile_flags=flags,
                             arg_types=[t["elem"], t["tab"], t["tab"], p, i32, i32, i32]),
            ExternalFunction("verify_down_emit", source_file=emit_source, include_dirs=inc, compile_flags=flags,
                             arg_types=[p, t["y"], t["y"], i32])]


def gemv2_bands(win, yout, tab0, tab1, gy, nbands, ngroups, per_band, rs):
    """X.gemv_bands for two rows: each weight element goes to the one-row tile once per row."""
    for _ in range_(nbands):
        ye = yout.acquire(2)
        for g in X.band_range(ngroups):
            we = win.acquire(1)
            gy(we, tab0, ye[0], g, per_band, rs)
            gy(we, tab1, ye[1], g, per_band, rs)
            win.release(1)
        yout.release(2)


def role_gemv2(win, yout, tab0, tab1, K, role, nbands, kk):
    q8 = role in X.Q8
    gemv2_bands(win, yout, tab0, tab1, K["gy8" if q8 else "gy"], nbands,
                X.role_groups(role, kk), X.role_per_band(role, kk), 4 if q8 else 2)


def dense_prep2(xin, tab0, tab1, prep, width, elements):
    X.prep_stream(xin, prep, tab0, width, elements)
    X.prep_stream(xin, prep, tab1, width, elements)


def dense_ffn2(win, xin, yout, tab0, tab1, ms0, ms1, K, down):
    """Dense gate/up and down stream each weight band once, keeping both decode accumulators."""
    dense_prep2(xin, tab0, tab1, K["prep"], X.HID, X.FFN.XM_ELEMS)
    gms = K["gms8" if "ffn" in X.Q8 else "gms"]
    groups = X.role_groups("ffn", X.HID)
    per_band = X.role_per_band("ffn", X.HID)
    for _ in range_(X.FFN.UP_PC):
        for dst in (X.C.MS_U, X.C.MS_G):
            for g in X.band_range(groups):
                we = win.acquire(1)
                gms(we, tab0, ms0, g, per_band, dst)
                gms(we, tab1, ms1, g, per_band, dst)
                win.release(1)
        ye = yout.acquire(2)
        K["act"](ms0, ye[0])
        K["act"](ms1, ye[1])
        yout.release(2)
    if DOWN_K:
        partial, multiply, emit = down
        groups = X.role_groups("ffn", DOWN_K)
        for segment in range_(X.FF // DOWN_K):
            dense_prep2(xin, tab0, tab1, K["prepf"], DOWN_K, DOWN_K * 4 // X.ELEM)
            for band in range_(X.FFN.DOWN_PC):
                for group in X.band_range(groups):
                    we = win.acquire(1)
                    multiply(we, tab0, tab1, partial, segment, band, group)
                    win.release(1)
        for band in range_(X.FFN.DOWN_PC):
            ye = yout.acquire(2)
            emit(partial, ye[0], ye[1], band)
            yout.release(2)
    else:
        dense_prep2(xin, tab0, tab1, K["prepf"], X.FF, X.FFN.H_ELEMS)
        role_gemv2(win, yout, tab0, tab1, K, "ffn", X.FFN.DOWN_PC, X.FF)


def ln_dense2(ain, aout, f_nr, f_lny, f_lnx):
    for _ in range_(NR):
        e = ain.acquire(3)
        o = aout.acquire(1)
        f_nr(e[0], e[1], e[2], o)
        aout.release(1)
        ain.release(3)
    # First both post-attention residuals/norms, then both FFN residuals.
    for _ in range_(2 * NR):
        e = ain.acquire(5)
        for i in range(2):
            o = aout.acquire(1)
            f_lny(e[0], e[1], e[3], e[4], o, i)
            aout.release(1)
        o = aout.acquire(1)
        f_lnx(e[0], e[1], e[3], e[4], e[2], o)
        aout.release(1)
        ain.release(5)


def dense_ffn_sequence(pw, px, py, a_pool, a_act, a_consts, xres, w_prods, x_prod,
                       y_conss, lni, lno, row_bytes, const_bytes, attn_out, res,
                       xm, hidden, ffn_out, entry, postln):
    """Host half of the two-row dense tail; norm and residual outputs retain the decode layout."""
    from layout import ELN, POOL_BYTES, POOL_FFN_UP, POOL_FFN_GATE, POOL_FFN_DOWN
    hid, act = X.HID, NR * row_bytes
    bt = X.bt

    def residual(r, ffn):
        base = r * row_bytes
        tg = TaskGroup()
        a, x = (a_act, bt(act, base + res, hid * 4)) if ffn else (xres, bt(NR * hid, r * hid, hid))
        b, y = (xres, bt(NR * hid, r * hid, hid)) if ffn else (a_act, bt(act, base + res, hid * 4))
        lni.fill(a, tap=x, wait=True, group=tg)
        lni.fill(a_consts, tap=bt(const_bytes, postln, ELN), wait=True, group=tg)
        lno.drain(b, tap=y, wait=True, group=tg)
        lno.drain(a_act, tap=bt(act, base + (entry if ffn else xm), ELN), wait=True, group=tg)
        lni.fill(a_act, tap=bt(act, base + (ffn_out if ffn else attn_out), hid * 4), wait=True, group=tg)
        tg.finish()

    for r in range(NR):
        residual(r, False)
        px.fill(x_prod, a_act, bt(act, r * row_bytes + xm, X.FFN.XM_ELEMS * X.ELEM))
    bb_h, bb_f = X.role_band_bytes("ffn", hid), X.role_band_bytes("ffn", X.FF)
    for c in range(X.N_CORES):
        py.drain(y_conss[c], a_act, y2_tap(act, row_bytes, hidden + c * X.FFN.UP_PC * YB, X.FFN.UP_PC * YB))
    for j in range(X.FFN.UP_PC):
        for c in range(X.N_CORES):
            off = (c * X.FFN.UP_PC + j) * bb_h
            pw.fill(w_prods[c], a_pool, bt(POOL_BYTES, POOL_FFN_UP + off, bb_h))
            pw.fill(w_prods[c], a_pool, bt(POOL_BYTES, POOL_FFN_GATE + off, bb_h))
    py.finish()
    n = X.FFN.DOWN_PC
    if DOWN_K:
        seg_bytes = X.role_band_bytes("ffn", DOWN_K)
        for segment in range(X.FF // DOWN_K):
            for r in range(NR):
                px.fill(x_prod, a_act, bt(act, r * row_bytes + hidden + segment * DOWN_K * 4, DOWN_K * 4))
            for c in range(X.N_CORES):
                offset = POOL_FFN_DOWN + c * n * bb_f + segment * seg_bytes
                tap = TensorAccessPattern((1, POOL_BYTES), offset,
                                          [1, n, seg_bytes // 2048, 2048], [0, bb_f, 2048, 1])
                pw.fill(w_prods[c], a_pool, tap)
    else:
        for r in range(NR):
            px.fill(x_prod, a_act, bt(act, r * row_bytes + hidden, X.FFN.H_ELEMS * X.ELEM))
    for c in range(X.N_CORES):
        if not DOWN_K:
            pw.fill(w_prods[c], a_pool, bt(POOL_BYTES, POOL_FFN_DOWN + c * n * bb_f, n * bb_f))
        py.drain(y_conss[c], a_act, y2_tap(act, row_bytes, ffn_out + c * n * YB, n * YB))
    py.finish()
    for r in range(NR):
        residual(r, True)


def prep2(xin, tab0, tab1, preps):
    """Each row's activation into its own table, one 4 KB element per call (an acquire(2) would make the x fifo
    three buffers deep)."""
    for tb in (tab0, tab1):
        for prep in preps:
            xe = xin.acquire(1)
            prep(xe, tb)
            xin.release(1)


def y2_tap(act_t: int, row_bytes: int, off: int, nbytes: int) -> TensorAccessPattern:
    """A core's band results as [band][row][64 f32], each row into its own act half."""
    return TensorAccessPattern((1, act_t), off, [1, nbytes // YB, NR, YB], [0, YB, row_bytes, 1])


def ln_router2(ain, aout, xs0, acc0, xs1, acc1, f_nr, f_ln, f_rc, f_ra, f_rf):
    """X.ln_router_body's stages for two rows: both entry norms, both residual norms, then one pass over the
    router's W for both rows (each row's sums in its own accumulator, in decode's order)."""
    for _ in range_(NR):
        e = ain.acquire(3)
        o = aout.acquire(1)
        f_nr(e[0], e[1], e[2], o)
        aout.release(1)
        ain.release(3)
    for xs in (xs0, xs1):
        e = ain.acquire(5)
        oo = aout.acquire(3)
        f_ln(e[0], e[1], e[3], e[4], e[2], oo[0], oo[1], oo[2])
        f_rc(oo[2], xs)
        aout.release(3)
        ain.release(5)
    for rb in range_(X.W_ELEMS):
        e = ain.acquire(1)
        f_ra(e, xs0, acc0, rb)
        f_ra(e, xs1, acc1, rb)
        ain.release(1)
    for acc in (acc0, acc1):
        o = aout.acquire(1)
        f_rf(acc, o)
        aout.release(1)


def ln2_router2(lni, lno, rows, postln, router):
    """Host side of ln_router2's second half. rows: per row (xres tap, out tap, res tap, xm tap, rout tap);
    postln: the norm weight's tap; router(group) fills W once."""
    p = Pipeline(3)
    for xres, out, res, xm, _ in rows:
        p.fill(lni, *xres)
        p.fill(lni, *postln)
        p.fill(lni, *out)
        p.drain(lno, *res)
        p.drain(lno, *xm)
    p.finish()                                       # res and xm of both rows are in DDR
    tg = TaskGroup()
    router(tg)
    for *_, rout in rows:
        lno.drain(rout[0], tap=rout[1], wait=True, group=tg)
    tg.finish()


def interleave(*gens):
    """Issue several host-sequence generators' transfers round-robin (each yields after a few transfers)."""
    live = list(gens)
    while live:
        for g in list(live):
            try:
                next(g)
            except StopIteration:
                live.remove(g)

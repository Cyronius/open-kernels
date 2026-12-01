"""Row helpers shared by the verify images: two rows in vlx.py and vax.py, two or four in vux.py (VUX_ROWS)."""

from __future__ import annotations

from aie.iron.controlflow import range_
from aie.helpers.taplib import TensorAccessPattern

import xcommon as X

import os as _os
# token rows a pass. VUX_ROWS=4 (vux.py only, OPEN-VERIFY-ROWS-4): the rows after the first keep their tables in the
# tile north of each main core
NR = int(_os.environ.get("VUX_ROWS", "2"))
YB = X.BAND_ROWS * 4


def gemv_rows_bands(win, yout, tabs, gy, nbands, ngroups, per_band, rs):
    """X.gemv_bands for a row per table: each weight element goes to the one-row tile once per row."""
    n = len(tabs)
    for _ in range_(nbands):
        ye = yout.acquire(n)
        for g in X.band_range(ngroups):
            we = win.acquire(1)
            for r, tb in enumerate(tabs):
                gy(we, tb, ye[r], g, per_band, rs)
            win.release(1)
        yout.release(n)


def gemv2_bands(win, yout, tab0, tab1, gy, nbands, ngroups, per_band, rs):
    gemv_rows_bands(win, yout, [tab0, tab1], gy, nbands, ngroups, per_band, rs)


def role_gemv_rows(win, yout, tabs, K, role, nbands, kk):
    gemv_rows_bands(win, yout, tabs, K["gy8"], nbands, X.role_groups(role, kk), X.role_per_band(role, kk), 4)


def role_gemv2(win, yout, tab0, tab1, K, role, nbands, kk):
    role_gemv_rows(win, yout, [tab0, tab1], K, role, nbands, kk)


def prep_rows(xin, tabs, preps):
    """Each row's activation into its own table, one 4 KB element per call (an acquire(2) would make the x fifo
    three buffers deep)."""
    for tb in tabs:
        for prep in preps:
            xe = xin.acquire(1)
            prep(xe, tb)
            xin.release(1)


def prep2(xin, tab0, tab1, preps):
    prep_rows(xin, [tab0, tab1], preps)


def y2_tap(act_t: int, row_bytes: int, off: int, nbytes: int) -> TensorAccessPattern:
    """A core's band results as [band][row][64 f32], each row into its own act half."""
    return TensorAccessPattern((1, act_t), off, [1, nbytes // YB, NR, YB], [0, YB, row_bytes, 1])


def ln_router_rows(ain, aout, *args):
    """X.ln_router_body's stages for several rows: every entry norm, every residual norm, then one pass over the
    router's W for all rows (each row's sums in its own accumulator, in decode's order).
    args: xs, acc of each row, then f_nr, f_ln, f_rc, f_ra, f_rf."""
    n = (len(args) - 5) // 2
    xss, accs = list(args[0:2 * n:2]), list(args[1:2 * n:2])
    f_nr, f_ln, f_rc, f_ra, f_rf = args[2 * n:]

    def entry():
        e = ain.acquire(3)
        o = aout.acquire(1)
        f_nr(e[0], e[1], e[2], o)
        aout.release(1)
        ain.release(3)
    for _ in range_(n):
        entry()
    for xs in xss:
        e = ain.acquire(5)
        oo = aout.acquire(3)
        f_ln(e[0], e[1], e[3], e[4], e[2], oo[0], oo[1], oo[2])
        f_rc(oo[2], xs)
        aout.release(3)
        ain.release(5)
    for rb in range_(X.W_ELEMS):
        e = ain.acquire(1)
        for xs, acc in zip(xss, accs):
            f_ra(e, xs, acc, rb)
        ain.release(1)
    for acc in accs:
        o = aout.acquire(1)
        f_rf(acc, o)
        aout.release(1)


def ln_router2(ain, aout, xs0, acc0, xs1, acc1, f_nr, f_ln, f_rc, f_ra, f_rf):
    ln_router_rows(ain, aout, xs0, acc0, xs1, acc1, f_nr, f_ln, f_rc, f_ra, f_rf)


def ln2_router2(lni, lno, rows, postln, router):
    """Host side of ln_router2's second half. rows: per row (xres tap, out tap, res tap, xm tap, rout tap);
    postln: the norm weight's tap; router(group) fills W once."""
    from ironutil import Pipeline
    from aie.iron import TaskGroup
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

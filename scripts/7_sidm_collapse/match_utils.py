"""Time-maximized overlap of two lensed waveforms F1 h0, F2 h0 (shared by fiona_collapse.py, post_collapse.py and
recompute_dchi2.py).

The search window must contain the arrival time of the primary image. With the phase exp(-i w' psi'(y')) removed,
the primary arrives at |t| f_* <~ 0.15 (xi_0 / r_F)^2 (measured on the LIGO and LISA grids, up to (xi_0/r_F)^2 = 94).
A fixed window of +-2/f_* (used before 2026-11-23) misses it for (xi_0 / r_F)^2 >~ 15, and Delta chi^2 then tends to
the full <|F|^2> rho^2 instead of the residual of the best match.
"""
import numpy as np

SPAN_FAC = 0.5          # window half-width in 1/f_*: max(2, SPAN_FAC (xi_0/r_F)^2), > 3x the measured delay
DT = 0.005              # coarse grid step in 1/f_* (as before)
CHUNK = 2000


def t_span(f_star, xr):
    """Half-width [s] of the time search for a halo with xi_0 / r_F = xr."""
    return max(2.0, SPAN_FAC * xr ** 2) / f_star


def best_time(X, f, f_star, span):
    """t maximizing |sum_f X e^{2 pi i f t}| over [-span, span]: coarse grid, then 3 refinements. Returns (t, max)."""
    n = int(np.ceil(2 * span * f_star / DT)) + 1
    ts = np.linspace(-span, span, n)
    m = lambda t: np.abs(np.exp(2j * np.pi * np.outer(t, f)) @ X)
    v = np.concatenate([m(ts[i:i + CHUNK]) for i in range(0, n, CHUNK)])
    t0, half = ts[np.argmax(v)], ts[1] - ts[0]
    for _ in range(3):
        ts = np.linspace(t0 - half, t0 + half, 41); v = m(ts); t0, half = ts[np.argmax(v)], half / 15
    if abs(t0) > 0.95 * span:
        print(f'WARNING best_time: t f* = {t0 * f_star:.2f} at the window edge ({span * f_star:.2f})', flush=True)
    return t0, v.max()


def best_match_dchi2(F1, F2, f, wgt, f_star, span):
    """rho^2 (1 - match^2) of F2 h0 against F1 h0, match maximized over amplitude, phase and time; (dchi2, t)."""
    t0, vmax = best_time(F1 * np.conj(F2) * wgt, f, f_star, span)
    n1, n2 = np.sum(np.abs(F1) ** 2 * wgt), np.sum(np.abs(F2) ** 2 * wgt)
    return n2 * (1 - min(vmax / np.sqrt(n1 * n2), 1.0) ** 2), t0

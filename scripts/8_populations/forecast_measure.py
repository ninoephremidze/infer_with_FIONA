"""Likelihoods of the sigma/m measurement forecast (used by forecast_measure_pop.py, which sets SM and LNP).

Posterior on sigma/m (log-uniform prior, 1-1e5 cm^2/g) for observed lensed counts n_b in bins of the lens mass, given
the expected counts lam[sigma/m, b]:
  * 'rate+mass' (post_rate):  prod_b Pois(n_b | lam_b(sigma)),
  * 'mass only' (post_mass):  the same plus an unknown background of other lenses (PBHs, stars, ...), flat in ln M_Lz
                              with a free amplitude (marginalized, log-uniform), so that only the lens-mass
                              distribution informs sigma/m.
interval(lp) returns the 2.5, 16, 50, 84, 97.5% points of the posterior.
These functions are copied unchanged from the earlier fixed-N forecast (scratch script
sidm_collapse_bounds/forecast_measure.py, not part of the papers); its binned_tau and driver are left out."""
import numpy as np
from scipy.special import gammaln, logsumexp

SM = np.geomspace(1.0, 1e5, 241)
LNP = -np.log(np.log(SM[-1] / SM[0]))                          # log-uniform prior density in ln sigma


def post_rate(n, lam):                                            # ln posterior on the SM grid, rate + mass
    return LNP + np.sum(n[None, :] * np.log(np.maximum(lam, 1e-300)) - lam - gammaln(n + 1)[None, :], 1)


def post_mass(n, lam):                                            # free flat background amplitude, marginalized
    amps = np.geomspace(1e-3, 1e3, 61)                            # background counts per bin
    lp = np.empty((len(SM), len(amps)))
    for a, A in enumerate(amps):
        L = lam + A
        lp[:, a] = np.sum(n[None, :] * np.log(L) - L - gammaln(n + 1)[None, :], 1)
    return LNP + logsumexp(lp, 1) - np.log(len(amps))


def interval(lp):
    p = np.exp(lp - lp.max()); c = np.cumsum(p * np.gradient(np.log(SM))); c /= c[-1]
    q = [SM[min(np.searchsorted(c, x), len(SM) - 1)] for x in (0.025, 0.16, 0.5, 0.84, 0.975)]
    return np.array(q)

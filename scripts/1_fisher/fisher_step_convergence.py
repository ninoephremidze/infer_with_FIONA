#!/usr/bin/env python
"""Convergence of the Fisher forecasts of Paper I, Sec. III, in the finite-difference step and the number of
frequencies: "central finite differences via FIONA, with step size eps ~ 2e-5, for which the forecasts are converged
to within 1%".

For each forecast source (LISA 10^4-10^7 and the five LIGO binaries, CIS lens with y = 0.3, x_c = 0.01, each at its
paired lens mass) this recomputes the Fisher matrix exactly as `fisher_forecasts.py compute` does (same waveform,
band, PSD, lens mass, bGO blend, marginalization over ln D_L and phi_0), for several settings (eps, n_f):

  (2e-5, 1024)  the paper's setting (must reproduce data/fisher_covariances.npz)
  (5e-6, 1024), (1e-5, 1024), (4e-5, 1024)   step halved/quartered and doubled
  (2e-5, 256), (2e-5, 2048)                  frequency grid

and writes sigma(ln M_Lz, y, x_c) at each source's native SNR for every setting. The comparison is printed by
paper/paper1/numbers_fisher_step.py.

  srun -p test -N 1 -c 112 --exclusive --mem=200G -t 120 \\
      python scripts/1_fisher/fisher_step_convergence.py --out data/paper/paper1/fisher_step_convergence.json

The source and band definitions below are copied from fisher_forecasts.py (keep the two in sync).
"""
import argparse
import json
import os
import time

import finufft  # noqa: F401 -- before any FIONA import
import numpy as np

from infer_with_fiona import paths, quadrature

Y_FID, XC_FID = 0.3, 0.01
SETTINGS = [(2e-5, 1024), (5e-6, 1024), (1e-5, 1024), (4e-5, 1024), (2e-5, 256), (2e-5, 2048)]
LISA_SOURCES = [('SMBHB_1e4', 1e4, 1e4), ('SMBHB_1e5', 1e5, 1e5), ('SMBHB_1e6', 1e6, 1e6), ('SMBHB_1e7', 1e7, 1e7)]
LIGO_SOURCES = [('BNS', 1.4, 1.4, 1e-3), ('NSBH', 10.0, 1.4, 1 / 256), ('BBH_10', 10.0, 10.0, 1 / 64),
                ('BBH_30', 30.0, 30.0, 1 / 16), ('BBH_60', 60.0, 60.0, 1 / 4)]
DETECTORS = {'LISA': (LISA_SOURCES, 3.0, 1e-4, 1.0), 'LIGO': (LIGO_SOURCES, 0.1, 10.0, 1000.0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(paths.CHECKS_DIR / 'fisher_step_convergence.json'))
    ap.add_argument('--n-workers', type=int, default=int(os.environ.get('SLURM_CPUS_ON_NODE', 8)))
    ap.add_argument('--only', default='', help='comma-separated source keys, e.g. LIGO_BBH_30 (default: all)')
    args = ap.parse_args()
    only = args.only.split(',') if args.only else None

    from pycbc.waveform import get_fd_waveform
    quadrature.get_schedule('cis').apply()
    from infer_with_fiona.fisher import lisa_psd, ligo_o4_psd, f_isco, f_1month, luminosity_distance
    from infer_with_fiona.fisher.fisher import _inner_product
    from infer_with_fiona.fisher.lensing import compute_F_and_derivatives
    from infer_with_fiona.fisher.utils import G_over_c3_Msun

    psds = {'LISA': lisa_psd, 'LIGO': ligo_o4_psd}
    shipped = np.load(paths.FISHER_COVARIANCES)
    out = dict(settings=[list(s) for s in SETTINGS], paper_setting=[2e-5, 1024], y=Y_FID, x_c=XC_FID, sources={})
    for det, (sources, z_s, fmin, fmax) in DETECTORS.items():
        D_L = luminosity_distance(z_s)
        for src in sources:
            name, m1, m2 = src[:3]
            key = f'{det}_{name}'
            if only and key not in only:
                continue
            dfreq = src[3] if det == 'LIGO' else (1e-8 if m1 >= 1e7 else 1e-7)
            M_tot, eta = m1 + m2, m1 * m2 / (m1 + m2) ** 2
            f_lo = max(f_1month(M_tot, eta, z_s), fmin)
            f_hi = min(0.2 / (M_tot * (1 + z_s) * G_over_c3_Msun), fmax)      # full IMRPhenomD band
            hp, _ = get_fd_waveform(approximant='IMRPhenomD', mass1=float(m1 * (1 + z_s)), mass2=float(m2 * (1 + z_s)),
                                    f_lower=float(f_lo), delta_f=float(dfreq), distance=float(D_L))
            fp, hpa = hp.sample_frequencies.numpy(), np.abs(hp.numpy())
            M_Lz = float(shipped[f'{key}_mlz'])                                  # w = 10 at f_*, as shipped
            f_cap = 250.0 / (8 * np.pi * G_over_c3_Msun * M_Lz)
            f_hi = min(f_hi, f_cap)
            rows = []
            for eps, n_f in SETTINGS:
                t0 = time.time()
                f = np.logspace(np.log10(f_lo), np.log10(f_hi), n_f)
                h0 = np.interp(f, fp, hpa, left=0., right=0.)
                S = psds[det](f)
                F, dL, dy, dx = [a[:, 0] for a in compute_F_and_derivatives(
                    M_Lz, np.array([Y_FID]), XC_FID, f, lens_model='CIS', n_workers=args.n_workers,
                    eps_logM=eps, eps_y=eps, eps_xc=eps)]
                h = F * h0
                der = [dL * h0, dy * h0, dx * h0, -h, 1j * h]                  # ln M_Lz, y, x_c, ln D, phi_0
                Fish = np.array([[_inner_product(a, b, S, f) for b in der] for a in der])
                cov = np.linalg.inv(Fish)[:3, :3]
                snr = float(np.sqrt(_inner_product(h, h, S, f).real))
                sig = np.sqrt(np.diag(cov).real)
                rows.append(dict(eps=eps, n_f=n_f, snr=snr, sigma=sig.tolist(), cov=cov.real.tolist(),
                                 cond=float(np.linalg.cond(Fish)), seconds=time.time() - t0))
                print(f'{key:16s} eps {eps:.0e} n_f {n_f:4d}: SNR {snr:8.2f}, sigma(lnM, y, x_c) = '
                      f'{sig[0]:.4g} {sig[1]:.4g} {sig[2]:.4g} ({rows[-1]["seconds"]:.0f} s)', flush=True)
            out['sources'][key] = dict(M_Lz=M_Lz, rows=rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(out, fh, indent=1)
    print('wrote', args.out)


if __name__ == '__main__':
    main()

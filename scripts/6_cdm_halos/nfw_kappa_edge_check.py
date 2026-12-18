"""Is the sharp kappa ~ 6 lower edge of the M_Lz = 1000 NFW posterior a likelihood feature or a table artifact?

Takes the run's max-likelihood sample and computes the log-likelihood ratio
  (1) along kappa in [3, 10] with every other parameter at that sample, F from the production table and from
      direct FIONA (NFW(psi0=kappa, xs=1), min-image reference, LAL convention), and
  (2) on a (kappa, log10 M_Lz) grid with the table, the other parameters at the max-L sample (y too).
Same noise realization (seed 1234), injection and waveform as the PE run.

Port of claude_scratch_tools/nfw/kappa_edge_check.py (Paper II, Section sec:mass_scans, NFW lens at 1000 Msun), run
2026-11-08 as Slurm job 59059696. Only the default output path changed.

Result, shipped as data/paper/cdm_ula/kappa_edge_check.json (48 KB): the table and direct FIONA give the same
likelihood along kappa (largest difference 8.8 in ln L over a range of about 9000, same maximum at kappa = 6.7), so the
edge is a feature of the likelihood, not of the table. The paper's numbers for the edge (kappa ~ 5.9, and the M_Lz
edge near 630 Msun at kappa = 10) are read off the shipped posterior by paper/paper2/numbers_nfw_kappa_edge.py,
which also prints the table-direct comparison from the json. The printed "recomputed logL" is the full log-likelihood,
not the ratio stored in the run, so it differs from the run's value by the noise log-likelihood.

Needs the run's result.json (outputs/runs/NFW_glworia_repro/..., not shipped: the shipped npz has no log_likelihood
column), the NFWkappa table cache and one 112-core node. The direct FIONA part takes about 1.5 h:
  sbatch -p sapphire -c 112 --mem=200G -t 4:00:00 --wrap "python scripts/6_cdm_halos/nfw_kappa_edge_check.py"
"""
import finufft  # noqa: F401 -- must precede any FIONA import
import glob, json, sys, time
import numpy as np
import bilby
from bilby.core.utils import random as bilby_random
from bilby.gw.source import _base_lal_cbc_fd_waveform
from scipy.constants import c as C_SI, G as G_SI
from infer_with_fiona import paths
from infer_with_fiona import amplification as A
from infer_with_fiona.fiona.axisym import FresnelNUFHTLensBatched

ROOT, GL_DIR, NW = str(paths.REPO_ROOT), str(paths.GL_RULES_DIR), 112
MTOW = 8.0 * np.pi * G_SI / C_SI ** 3 * 1.9884099e+30
DUR, FS = 4.0, 2048.0
KAP = np.round(np.arange(3.0, 10.001, 0.1), 2)

Ftab = A.HybridF(0.1, 10.0, 0.1, 5.0, 201, 0.1, 2000.0, FS / 2, GL_DIR, NW, root=ROOT,
                 gl_schedule='steep_core', switch_path=str(paths.BGO_SWITCH['NFWkappa']), switch_eps=1e-3,
                 time_reference='min_image', fourier_convention='lal',
                 cache_dir=str(paths.TABLE_CACHE_DIR), lens_model='NFWkappa')

RUN = paths.RUNS_DIR / 'NFW_glworia_repro'
f = glob.glob(f'{RUN}/NFW_glworia_repro_mlz1000_kappa8_y0.3*/*_result.json')[0]
post = json.load(open(f))['posterior']['content']
imax = int(np.argmax(post['log_likelihood']))
INJ = dict(mass_1=30.0, mass_2=30.0, a_1=0.0, a_2=0.0, tilt_1=0.0, tilt_2=0.0, phi_12=0.0, phi_jl=0.0,
           theta_jn=1.0471975511965976, psi=1.5707963267948966, phase=1.5707963267948966,
           geocent_time=1126259642.413, ra=1.375, dec=-1.2108, luminosity_distance=500.0,
           y=0.3, MLz=1000.0, lp=8.0)
SAMP = dict(INJ, **{k: post[k][imax] for k in INJ if k in post})
print('posterior lacks:', [k for k in INJ if k not in post], flush=True)
print('max-L sample:', {k: round(float(v), 4) for k, v in SAMP.items() if k in ('MLz', 'y', 'lp')},
      'logL', post['log_likelihood'][imax], flush=True)

CUR = {}


def source(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2,
           phi_jl, theta_jn, phase, MLz, y, lp, **kw):
    wk = dict(waveform_approximant='IMRPhenomXHM', reference_frequency=50.0, minimum_frequency=20.0,
              maximum_frequency=frequency_array[-1], catch_waveform_errors=False, pn_spin_order=-1,
              pn_tidal_order=-1, pn_phase_order=-1, pn_amplitude_order=0)
    wk.update(kw)
    h = _base_lal_cbc_fd_waveform(frequency_array=frequency_array, mass_1=mass_1, mass_2=mass_2,
                                  luminosity_distance=luminosity_distance, theta_jn=theta_jn, phase=phase,
                                  a_1=a_1, a_2=a_2, tilt_1=tilt_1, tilt_2=tilt_2, phi_12=phi_12,
                                  phi_jl=phi_jl, **wk)
    if 'F' in CUR:
        F = CUR['F'][round(float(lp), 2)]
    else:
        F = Ftab(MTOW * MLz * np.where(frequency_array <= 0, 1e-3, frequency_array), lp, y)
    return dict(plus=h['plus'] * F, cross=h['cross'] * F)


wg = bilby.gw.WaveformGenerator(duration=DUR, sampling_frequency=FS, frequency_domain_source_model=source,
                                parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
                                waveform_arguments=dict(waveform_approximant='IMRPhenomXHM',
                                                        reference_frequency=50.0, minimum_frequency=20.0))
bilby_random.seed(1234)
ifos = bilby.gw.detector.InterferometerList(['H1', 'L1'])
ifos.set_strain_data_from_power_spectral_densities(sampling_frequency=FS, duration=DUR,
                                                   start_time=INJ['geocent_time'] - 2)
ifos.inject_signal(waveform_generator=wg, parameters=INJ)
like = bilby.gw.likelihood.GravitationalWaveTransient(interferometers=ifos, waveform_generator=wg)

# sanity: recompute the max-L sample's likelihood with the table
like.parameters.update(SAMP)
print(f'recomputed logL {like.log_likelihood():.3f} (run: {post["log_likelihood"][imax]:.3f})', flush=True)

freqs = np.arange(0.0, FS / 2 + 1e-9, 1.0 / DUR)
w_all = MTOW * SAMP['MLz'] * np.where(freqs <= 0, 1e-3, freqs)
band = freqs >= 20.0
FT = {k: Ftab(w_all, k, SAMP['y']) for k in KAP}
t0 = time.time()
solver = FresnelNUFHTLensBatched([A.FWT.make_lens('NFWkappa', k) for k in KAP], gl_dir=GL_DIR, n_workers=NW,
                                 print_timing=False)
wb = w_all[band]
raw = solver(wb, np.array([SAMP['y']]))
FD = {}
for i, k in enumerate(KAP):
    Fd = A.to_fourier_convention(raw[:, i, 0] * A.time_reference_factor(wb, k, SAMP['y'], 'min_image', 'NFWkappa'),
                                 'lal')
    full = FT[k].copy(); full[band] = Fd; FD[k] = full
print(f'direct FIONA in {time.time() - t0:.0f} s; max |F_tab - F_dir| in band per kappa:',
      ' '.join(f'{k:g}:{np.abs(FT[k][band] - FD[k][band]).max():.1e}' for k in KAP[::5]), flush=True)

res = {'kappa': KAP.tolist(), 'samp': {k: float(v) for k, v in SAMP.items()}}
for name, Fset in (('table', FT), ('direct', FD)):
    CUR['F'] = Fset
    out = []
    for k in KAP:
        like.parameters.update(dict(SAMP, lp=float(k)))
        out.append(like.log_likelihood_ratio())
    res[name] = out
    print(name, ' '.join(f'{k:g}:{v:.1f}' for k, v in zip(KAP[::5], out[::5])), flush=True)
CUR.pop('F')

LM = np.linspace(2.7, 3.3, 31)
grid = np.zeros((len(KAP), len(LM)))
for i, k in enumerate(KAP):
    for j, lm in enumerate(LM):
        like.parameters.update(dict(SAMP, lp=float(k), MLz=float(10 ** lm)))
        grid[i, j] = like.log_likelihood_ratio()
res['log10MLz'] = LM.tolist(); res['grid_table'] = grid.tolist()
res['post_kappa_min'] = float(np.min(post['lp'])); res['post_kappa_q01'] = float(np.percentile(post['lp'], 1))
OUT = sys.argv[1] if len(sys.argv) > 1 else str(paths.DATA_DIR / 'paper' / 'cdm_ula' / 'kappa_edge_check.json')
json.dump(res, open(OUT, 'w'))
print('done', flush=True)

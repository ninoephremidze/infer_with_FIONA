"""Paper I, App. A (injected data): "Our noise realization is bit-for-bit identical to that of the released glworia
scripts, and remains identical under every bilby release we tested between 2.1.2, the first able to run those
scripts, and 2.8.1."

The noise of every benchmark run is drawn by bilby itself: bilby.core.utils.random.seed(seed), then
InterferometerList(['H1', 'L1']).set_strain_data_from_power_spectral_densities(sampling_frequency, duration,
start_time = geocent_time - 2), over bilby's default PSD. scripts/4_inference/run_inference_cis.py makes exactly
these calls with seed 1234, 4 s, 2048 Hz, geocent_time 1126259642.413. glworia's released scripts/PE_full.py (commit
in glworia_comparison/glworia_base_commit.txt) makes the same calls with the values in its benchmark configs
(glworia_comparison/configs/*.json, "misc" and "injection_parameters"), with no other draw from bilby's random
generator in between. The fingerprint of a realization is the SHA-256 of the H1 and L1 frequency-domain strain
(complex128 bytes).

This script
  1. checks that the four glworia benchmark configs give the same seed, duration, sampling rate and start time as
     run_inference_cis.py (so the two codes request the same realization),
  2. draws the realization with the installed bilby, both ways (our call sequence, and glworia's, configured from
     its config file), and compares the fingerprints,
  3. compares them with data/paper/paper1/bilby_noise_fingerprints.json, the fingerprints drawn under every bilby
     release from 2.1.2 to 2.8.1 by `--scan` (each release pip-installed without dependencies into
     outputs/bilby_versions/<version>, on top of the installed numpy/scipy/lal; releases up to 2.4.0 import a scipy
     symbol removed in scipy 1.14, so scipy 1.13.1 is added to their directory), and checks that they are all
     equal. The noise is drawn by numpy's generator, so the scipy version does not enter it.

  python paper/paper1/numbers_noise_identity.py            # checks 1-3 (installed bilby only, a few seconds)
  python paper/paper1/numbers_noise_identity.py --scan     # redo the release scan (needs pip and network)
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

from infer_with_fiona import paths

SEED, DURATION, FS, GEOCENT = 1234, 4.0, 2048.0, 1126259642.413      # run_inference_cis.py
CONFIGS = sorted((paths.REPO_ROOT / 'glworia_comparison' / 'configs').glob('MLz_*.json'))
FINGERPRINTS = paths.DATA_DIR / 'paper' / 'paper1' / 'bilby_noise_fingerprints.json'
VERSIONS = ['2.1.2', '2.2.0', '2.2.1', '2.2.2', '2.2.2.1', '2.2.3', '2.3.0', '2.4.0', '2.5.0', '2.5.1', '2.5.2',
            '2.6.0', '2.7.0', '2.7.1', '2.8.0', '2.8.1']
PAPER = dict(first='2.1.2', last='2.8.1')
OLD_SCIPY = '1.13.1'

# Run in a fresh interpreter for each bilby release: prints {"version": ..., "ours": sha, "glworia": sha}.
_CHILD = r'''
import hashlib, json, sys
import numpy as np
import bilby

def draw(seed, duration, fs, start):
    bilby.core.utils.random.seed(seed)
    ifos = bilby.gw.detector.InterferometerList(["H1", "L1"])
    ifos.set_strain_data_from_power_spectral_densities(sampling_frequency=fs, duration=duration, start_time=start)
    h = hashlib.sha256()
    for ifo in ifos:
        h.update(np.ascontiguousarray(ifo.strain_data.frequency_domain_strain, dtype=np.complex128).tobytes())
    return h.hexdigest()

seed, duration, fs, geocent, cfg = json.loads(sys.argv[1])
misc, inj = cfg["misc"], cfg["injection_parameters"]
out = dict(version=bilby.__version__,
           ours=draw(seed, duration, fs, geocent - 2),
           glworia=draw(misc["seed"], misc["duration"], misc["sampling_frequency"], inj["geocent_time"] - 2))
print(json.dumps(out))
'''


def fingerprint(pythonpath=None):
    """Fingerprints (ours, glworia's) with the bilby found on `pythonpath` (default: the installed one)."""
    cfg = json.load(open(CONFIGS[0]))
    env = dict(os.environ)
    if pythonpath:
        env['PYTHONPATH'] = str(pythonpath) + os.pathsep + env.get('PYTHONPATH', '')
    r = subprocess.run([sys.executable, '-c', _CHILD, json.dumps([SEED, DURATION, FS, GEOCENT, cfg])],
                       capture_output=True, text=True, env=env)
    if r.returncode != 0:
        return dict(error=r.stderr.strip().splitlines()[-1] if r.stderr.strip() else 'failed')
    return json.loads(r.stdout.strip().splitlines()[-1])


def scan(versions=VERSIONS):
    base = paths.OUTPUTS_DIR / 'bilby_versions'
    res = {}
    for v in versions:
        target = base / v
        if not (target / 'bilby').exists():
            subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps', '--target', str(target),
                            f'bilby=={v}'], check=True)
        res[v] = fingerprint(target)
        if 'btdtri' in res[v].get('error', ''):       # releases <= 2.4.0 import a symbol scipy >= 1.14 removed
            subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps', '--target', str(target),
                            f'scipy=={OLD_SCIPY}'], check=True)
            res[v] = dict(fingerprint(target), scipy=OLD_SCIPY)
        print(v, res[v], flush=True)
    os.makedirs(FINGERPRINTS.parent, exist_ok=True)
    with open(FINGERPRINTS, 'w') as fh:
        json.dump(dict(seed=SEED, duration=DURATION, sampling_frequency=FS, start_time=GEOCENT - 2,
                       note='SHA-256 of H1 and L1 frequency-domain strain (complex128); pip install --no-deps '
                            'bilby==<version> over the installed environment (scipy ' + OLD_SCIPY + ' added where '
                            'the release needs it)',
                       python=sys.version.split()[0], results=res), fh, indent=1)
    print('wrote', FINGERPRINTS)


def make(verbose=True):
    """Run checks 1-3. Returns (summary, ok)."""
    cfgs = [json.load(open(p)) for p in CONFIGS]
    same_setup = all((c['misc']['seed'], c['misc']['duration'], c['misc']['sampling_frequency'],
                      c['injection_parameters']['geocent_time'], c['misc']['zero_noise'])
                     == (SEED, DURATION, FS, GEOCENT, False) for c in cfgs)
    now = fingerprint()
    rec = json.load(open(FINGERPRINTS))['results'] if FINGERPRINTS.exists() else {}
    ok_versions = [v for v, r in rec.items() if 'ours' in r]
    hashes = {r[k] for r in rec.values() if 'ours' in r for k in ('ours', 'glworia')}
    failed = {v: r['error'] for v, r in rec.items() if 'error' in r}
    summ = dict(installed=now, recorded_versions=ok_versions, failed_versions=failed, n_distinct=len(hashes))
    checks = {
        'glworia configs request the same seed, duration, rate and start time': same_setup and len(cfgs) == 4,
        'installed bilby: our realization is bit-for-bit glworia\'s': now.get('ours') == now.get('glworia') != None,
        f'identical under every release {PAPER["first"]}-{PAPER["last"]} (recorded scan)':
            len(hashes) == 1 and set(VERSIONS) <= set(ok_versions) and now.get('ours') in hashes,
    }
    if verbose:
        print(f'{len(cfgs)} glworia benchmark configs: seed/duration/rate/start as run_inference_cis.py: {same_setup}')
        print(f'installed bilby {now.get("version")}: ours {now.get("ours", "")[:16]}..., '
              f'glworia {now.get("glworia", "")[:16]}...')
        for v, r in rec.items():
            print(f'  bilby {v:8s} ' + (f'ours {r["ours"][:16]}... glworia {r["glworia"][:16]}...' if 'ours' in r
                                         else f'could not run: {r["error"]}'))
        print(f'{len(ok_versions)} releases ran, {len(hashes)} distinct fingerprint(s) (paper: identical between '
              f'{PAPER["first"]} and {PAPER["last"]})')
        for name, v in checks.items():
            print(f'  {name}: matches paper: {v}')
    return summ, all(checks.values())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scan', action='store_true', help='pip-install every release and record its fingerprint')
    if ap.parse_args().scan:
        scan()
    _, ok = make()
    print('all match paper:', ok)

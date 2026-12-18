"""Download the Klein et al. (2016) LISA MBHB catalogs (Barausse's page) and convert them to .npy for lisa_catalog.py.

Source: https://people.sissa.it/~barausse/catalogs/Klein16_{PopIII,Q3delays,Q3nodelays}.dat.bz2 (the files used for the
paper were fetched on 2026-12-04; their md5 sums are checked below). Writes $KLEIN16_DIR (default
outputs/populations/klein16_catalogs): the .dat.bz2 downloads and Klein16_<name>.npy = np.loadtxt of the .dat, after
writing the three-digit exponents that lack the 'E' (e.g. '.25418-250') as '.25418E-250'. This reproduces the paper's
.npy files exactly (checked for Klein16_Q3delays).
About 407 MB in total (PopIII alone: 42 MB .bz2, 134 MB .npy). Not shipped with the repository.

  python scripts/8_populations/fetch_klein16.py            (all three; PopIII conversion takes a few minutes)
"""
import bz2, hashlib, io, os, re, sys, urllib.request
import numpy as np
from infer_with_fiona import paths

URL = 'https://people.sissa.it/~barausse/catalogs/{}.dat.bz2'
MD5 = {'Klein16_PopIII': '8521a96a5a2a9ff67247fd704e5cc861',
       'Klein16_Q3delays': '4aeddf6a67e1ef6a02f7e8f7a8f21624',
       'Klein16_Q3nodelays': 'e05df40167b7c91d873bd2f308239711'}
OUT = os.environ.get('KLEIN16_DIR', str(paths.OUTPUTS_DIR / 'populations' / 'klein16_catalogs'))


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    for name in (sys.argv[1:] or MD5):
        bz = os.path.join(OUT, f'{name}.dat.bz2')
        if not os.path.exists(bz):
            print('downloading', URL.format(name), flush=True)
            urllib.request.urlretrieve(URL.format(name), bz)
        m = md5(bz)
        print(f'{name}.dat.bz2 md5 {m}', 'OK' if m == MD5[name] else f'DIFFERS from the paper download ({MD5[name]})')
        npy = os.path.join(OUT, f'{name}.npy')
        if not os.path.exists(npy):
            with bz2.open(bz, 'rt') as f:
                txt = re.sub(r'(\d)([+-]\d{3})(?=\s|$)', r'\1E\2', f.read())
            np.save(npy, np.loadtxt(io.StringIO(txt)))
        print('  ->', npy, np.load(npy, mmap_mode='r').shape, flush=True)

"""Paper I: wall time of the Fisher forecasts.

Quoted numbers checked here:
  Abstract      "A Fisher forecast for a single lens mass now takes O(10) seconds on 112 CPU cores"
  Sec. III      "a Fisher forecast for one lens mass takes 3-15 s on a single 112-core node, and evaluating 100 source
                 positions in the same call takes only 22-29 s"
  Conclusions   "a Fisher forecast for a single lens mass takes 3-15 s on one 112-core node"

The measurement is scripts/1_fisher/fisher_timing.py: F and its derivatives in (ln M_Lz, y, x_c) on the full band of
each of the nine forecast sources (1024 frequencies, step 2e-5), for 1 and for 100 source positions per call. The
paper's numbers come from its run of 2026-11-13 on one exclusive 112-core Intel Xeon Platinum 8480CL (Sapphire Rapids)
node of the FASRC Cannon cluster (Slurm job 60303847, partition sapphire), shipped as
data/paper/paper1/fisher_timing_paper_60303847.log (one timed call per case, rounded to 0.1 s). The ranges are rounded
half up to whole seconds, as in the paper.

If data/paper/paper1/fisher_timing_test_node.json exists (the same script rerun, see paper/README.md),
its times are printed next to the paper's for comparison. Wall times depend on the node and on its load, so this
rerun is informational and is not part of the paper check.

Inputs (committed): data/paper/paper1/fisher_timing_paper_60303847.log [, data/paper/paper1/fisher_timing_test_node.json]
  python paper/paper1/numbers_fisher_timing.py
"""
import json
import re

from infer_with_fiona import paths

D = paths.DATA_DIR / 'paper' / 'paper1'
PAPER_LOG = D / 'fisher_timing_paper_60303847.log'
RERUN = D / 'fisher_timing_test_node.json'
PAPER = dict(single=(3, 15), batch100=(22, 29))


def half_up(x):
    return int(x + 0.5)


def read_log(path=PAPER_LOG):
    """{(source, n_y): seconds} from a fisher_timing log."""
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r'(\S+)\s+n_y\s+(\d+):\s+([\d.]+) s', line)
        if m:
            out[(m.group(1), int(m.group(2)))] = float(m.group(3))
    return out


def ranges(t):
    one = [v for (k, n), v in t.items() if n == 1]
    hun = [v for (k, n), v in t.items() if n == 100]
    return (min(one), max(one)), (min(hun), max(hun))


def make(verbose=True):
    """Compute and print the numbers. Returns (summary, ok)."""
    t = read_log()
    single, batch = ranges(t)
    summ = dict(single=single, batch100=batch, n_cases=len(t))
    rerun = None
    if RERUN.exists():
        r = json.load(open(RERUN))
        tr = {(row['source'], row['n_y']): row['seconds'][0] for row in r['rows']}
        trm = {(row['source'], row['n_y']): min(row['seconds']) for row in r['rows']}
        rerun = dict(node=r['node'], t=tr, single=ranges(tr)[0], batch100=ranges(tr)[1],
                     single_min=ranges(trm)[0], batch100_min=ranges(trm)[1])
        summ['rerun'] = rerun
    checks = {
        'one lens mass, one source position: 3-15 s': tuple(map(half_up, single)) == PAPER['single'],
        '100 source positions in the same call: 22-29 s': tuple(map(half_up, batch)) == PAPER['batch100'],
        'abstract O(10) s: every single-position forecast within 1-30 s': all(1 <= v < 30 for (k, n), v in t.items()
                                                                              if n == 1),
    }
    if verbose:
        print('paper measurement (job 60303847, exclusive 112-core Xeon 8480CL node):')
        print(f'  {"source":16s} {"n_y = 1":>8s} {"n_y = 100":>10s}' + ('   rerun: n_y = 1   n_y = 100' if rerun else ''))
        for k in dict.fromkeys(k for k, _ in t):
            line = f'  {k:16s} {t[(k, 1)]:7.1f}s {t[(k, 100)]:9.1f}s'
            if rerun and (k, 1) in rerun['t']:
                line += f'   {rerun["t"][(k, 1)]:13.1f}s {rerun["t"][(k, 100)]:10.1f}s'
            print(line)
        print(f'one position: {single[0]:.1f}-{single[1]:.1f} s -> {half_up(single[0])}-{half_up(single[1])} s '
              f'(paper: 3-15 s); 100 positions: {batch[0]:.1f}-{batch[1]:.1f} s -> {half_up(batch[0])}-'
              f'{half_up(batch[1])} s (paper: 22-29 s)')
        if rerun:
            n = rerun['node']
            print(f'rerun on {n.get("host")} ({n.get("cpu_model")}, {n.get("cpus_on_node")} CPUs, partition '
                  f'{n.get("slurm_partition")}, job {n.get("slurm_job_id")}): one position '
                  f'{rerun["single"][0]:.1f}-{rerun["single"][1]:.1f} s, 100 positions {rerun["batch100"][0]:.1f}-'
                  f'{rerun["batch100"][1]:.1f} s (first call; fastest of repeats: {rerun["single_min"][0]:.1f}-'
                  f'{rerun["single_min"][1]:.1f} s and {rerun["batch100_min"][0]:.1f}-{rerun["batch100_min"][1]:.1f} s)'
                  ' [informational]')
        else:
            print(f'no rerun found at {RERUN.relative_to(paths.REPO_ROOT)}')
        for name, v in checks.items():
            print(f'  {name}: matches paper: {v}')
    return summ, all(checks.values())


if __name__ == '__main__':
    _, ok = make()
    print('all match paper:', ok)

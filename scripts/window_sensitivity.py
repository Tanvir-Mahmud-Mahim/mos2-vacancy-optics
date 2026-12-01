"""Sensitivity of the results to the upper edge of the integration window.

Recomputes the absorption per vacancy of the size series and the ratios of
the arrangement series for upper edges E_g - 0.3, E_g - 0.2 (default), and
E_g - 0.1 eV. Relaxed structures are treated separately, with the gap of the
relaxed layer and ratios to the relaxed single vacancy. Writes
data/window_sensitivity.json.
"""
import os, json, glob
import numpy as np

D = os.path.join(os.path.dirname(__file__), '..', 'data')


def asub(d, hi):
    o = d['omega']; m = (o > 0.15) & (o < hi)
    return float(np.trapezoid(d['sigma'][m], o[m]))


def main():
    sc = json.load(open(os.path.join(D, 'size_convergence.json')))
    gap = sc['gap']
    out = {'gap': gap, 'size': {}, 'arr': {}}
    for cut in (0.3, 0.2, 0.1):
        hi = gap - cut
        size = {}
        for r in sc['rows']:
            d = np.load(os.path.join(D, 'exact', f"v1_N{r['N']}.npz"))
            size[r['N']] = asub(d, hi) * float(d['area'])
        out['size'][f'{cut}'] = size
        arr = {}
        s1 = np.load(os.path.join(D, 'exact', 'arr', 'single.npz'))
        k1 = asub(s1, hi) * float(s1['area'])
        for f in sorted(glob.glob(os.path.join(D, 'exact', 'arr', '*.npz'))):
            d = np.load(f); nv = len(d['removed'])
            if nv and 'relaxed' not in f:
                arr[os.path.basename(f)[:-4]] = asub(d, hi) * float(d['area']) / nv / k1
        out['arr'][f'{cut}'] = arr
    pr = os.path.join(D, 'exact', 'check', 'prim_relaxed.npz')
    if os.path.exists(pr):
        e = np.load(pr)['eigs']; gr = float(e[:, 13].min() - e[:, 12].max())
        sr = np.load(os.path.join(D, 'exact', 'arr', 'single_relaxed.npz'))
        rel = {}
        for f in sorted(glob.glob(os.path.join(D, 'exact', 'arr', '*_relaxed.npz'))):
            name = os.path.basename(f)[:-4]
            if name == 'single_relaxed':
                continue
            d = np.load(f); nv = len(d['removed'])
            rel[name] = {f'{c}': asub(d, gr - c) * float(d['area']) / nv / (asub(sr, gr - c) * float(sr['area']))
                         for c in (0.3, 0.2, 0.1)}
        out['relaxed_ratios'] = rel
        out['gap_relaxed'] = gr
        print('relaxed', {k: {c: round(v, 3) for c, v in r.items()} for k, r in rel.items()})
    big = max(int(n) for n in out['size']['0.2'])
    dev_size = max(abs(out['size'][c][n] / out['size'][c][big] - out['size']['0.2'][n] / out['size']['0.2'][big])
                   for c in ('0.3', '0.1') for n in out['size']['0.2'])
    dev_ratio = max(abs(out['arr'][c][k] - out['arr']['0.2'][k]) for c in ('0.3', '0.1') for k in out['arr']['0.2'])
    kap = {c: out['size'][c][big] for c in out['size']}
    out['summary'] = dict(kappa_big=kap, max_change_size_relative=dev_size, max_change_ratio=dev_ratio)
    json.dump(out, open(os.path.join(D, 'window_sensitivity.json'), 'w'), indent=1)
    print(json.dumps(out['summary'], indent=1))
    for c in ('0.3', '0.2', '0.1'):
        print(c, {k: round(v, 2) for k, v in out['arr'][c].items() if 'r0' not in k})


if __name__ == '__main__':
    main()

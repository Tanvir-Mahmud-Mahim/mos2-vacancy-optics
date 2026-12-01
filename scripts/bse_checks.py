"""Checks of the model Bethe-Salpeter calculation (Supplementary material).

1. Without the electron-hole interaction and without a scissor, the BSE code
   must reproduce the independent-particle conductivity of optics_exact.
2. A-exciton binding energy of the relaxed pristine layer against the
   k-point mesh (24x24 to 48x48), compared with the Wannier model with the
   same masses (data/exciton_wannier.json) and with experiment.
3. For the relaxed single vacancy (hBN parameters): dependence on the width
   of the atomic charges (sigma) and on the energy window of the active states.
Reads the run directory of bse_collect.py; writes data/bse_checks.json.
"""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from mos2hamop import bse

D = os.path.join(os.path.dirname(__file__), '..', 'data')
RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', '..', 'run', 'BSE')
OM = np.linspace(0.05, 3.0, 591)
HBN = dict(eps=4.45, chi2d=34.0 / (2 * np.pi))
FREE = dict(eps=1.0, chi2d=6.6)


def load(n):
    p = os.path.join(RUN, n + '.pkl')
    return pickle.load(open(p, 'rb')) if os.path.exists(p) else None


def a_exciton(d, env, sc, sigma=0.8, win=0.4):
    dd = bse.restrict(d['data'], d['edges'], win, win)
    r = bse.solve_bse(dd, d['orb_atom'], d['tau'], d['cell'], scissor=sc, sigma=sigma, **env)
    s, st = bse.bse_sigma(r, OM, eta=0.04)
    r0 = bse.solve_bse(dd, d['orb_atom'], d['tau'], d['cell'], scissor=sc, kernel=False)
    EA = float(r['w'][np.nonzero(st > 0.05 * st.max())[0][0]])
    return EA, float(r0['w'].min() - EA), s


def main():
    out = {}
    # 1. independent-particle limit
    for n in ('prim_rel_k24', 'single_rel'):
        d = load(n)
        if d is None:
            continue
        r = bse.solve_bse(d['data'], d['orb_atom'], d['tau'], d['cell'], kernel=False)
        s, _ = bse.bse_sigma(r, d['omega'], eta=0.08)
        # transitions below this energy involve only active states (in-gap levels lie at
        # most 1.3 eV above the valence-band maximum, active states reach wv below it)
        hi = min((d['edges'][1] - d['edges'][0]) + min(d['window']), 1.3 + d['window'][0]) - 0.3
        m = d['omega'] < hi
        out.setdefault('ip_limit', {})[n] = dict(max_abs_diff=float(np.abs(s[m] - d['sigma_ip'][m]).max()),
                                                 max_sigma=float(d['sigma_ip'][m].max()), up_to=float(d['omega'][m].max()))
        print('IP limit', n, out['ip_limit'][n])
    # 2. k-mesh convergence of the A exciton
    wan = json.load(open(os.path.join(D, 'exciton_wannier.json')))
    for k in (24, 30, 36, 48):
        d = load(f'prim_rel_k{k}')
        if d is None:
            continue
        gK = min(dk['e'][~dk['occ']].min() - dk['e'][dk['occ']].max() for dk in d['data'] if dk['occ'].any() and (~dk['occ']).any())
        row = {}
        for name, env, gap in (('hBN', HBN, 2.160), ('free', FREE, 2.7)):
            EA, Eb, _ = a_exciton(d, env, gap - gK)
            row[name] = dict(A=EA, binding=Eb)
        out.setdefault('kmesh', {})[str(k)] = row
        print('k', k, {n: (round(v['A'], 3), round(v['binding'], 3)) for n, v in row.items()})
    out['wannier'] = {n: v['Eb_1s'] for n, v in wan['wannier'].items()}
    out['masses'] = wan['masses']
    # 3. sensitivity for the relaxed single vacancy
    d, p = load('single_rel'), load('prim_rel_k30') or load('prim_rel_k24')
    if d is not None and p is not None:
        area = abs(np.linalg.det(d['cell'][:2, :2]))
        gK = min(dk['e'][~dk['occ']].min() - dk['e'][dk['occ']].max() for dk in p['data'] if dk['occ'].any() and (~dk['occ']).any())
        sc = 2.160 - gK
        for sig, win in ((0.8, 0.4), (0.5, 0.4), (1.2, 0.4), (0.8, 0.3), (0.8, 0.5)):
            EA, _, sp = a_exciton(p, HBN, sc, sigma=sig, win=win)
            dd = bse.restrict(d['data'], d['edges'], win, win)
            r = bse.solve_bse(dd, d['orb_atom'], d['tau'], d['cell'], scissor=sc, sigma=sig, emax=EA + 0.3, **HBN)
            s, st = bse.bse_sigma(r, OM, eta=0.04)
            m = (OM > 0.15) & (OM < EA - 0.2)
            kap = float(np.trapezoid((s - sp)[m], OM[m]) * area)
            low = float(EA - r['w'].min())
            out.setdefault('sensitivity', []).append(dict(sigma=sig, window=win, A=EA, kappa=kap, lowest_below_A=low))
            print('sens', sig, win, round(EA, 3), round(kap, 1), round(low, 3))
            del r, dd
    json.dump(out, open(os.path.join(D, 'bse_checks.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

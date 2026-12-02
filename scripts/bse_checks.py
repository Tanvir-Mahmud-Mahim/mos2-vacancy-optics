"""Checks of the model Bethe-Salpeter calculation (Supplementary material).

1. Without the electron-hole interaction and without a scissor, the BSE code
   must reproduce the independent-particle conductivity of optics_exact.
2. A-exciton binding energy of the relaxed pristine layer against the
   k-point mesh (24x24 to 48x48), with the screened attraction only (the
   exchange term raises the A exciton by about 0.02 eV on the 30x30 mesh),
   compared with the Wannier model with the same masses
   (data/exciton_wannier.json) and with experiment.
3. For the relaxed single vacancy (hBN parameters, final model with the
   exchange term, the HSE06 level corrections and the final active space, run
   directory given as second argument): dependence on the width of the atomic charges (sigma).
   The dependence on the active space is computed by bse_convergence.py.
4. Plane-wave cutoff of the transition densities of the exchange term (4 and
   6 1/Angstrom, run directories RUN and RUN + '_g6', active space 0.4 eV).
Reads the run directories of bse_collect.py; writes data/bse_checks.json.
"""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from mos2hamop import bse
sys.path.insert(0, os.path.dirname(__file__))
import bse_analysis as BA

D = os.path.join(os.path.dirname(__file__), '..', 'data')
RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', '..', 'run', 'BSE')
OM = np.linspace(0.05, 3.0, 591)
HBN = dict(eps=4.45, chi2d=34.0 / (2 * np.pi))
FREE = dict(eps=1.0, chi2d=6.6)


def load(n):
    p = os.path.join(RUN, n + '.pkl')
    return pickle.load(open(p, 'rb')) if os.path.exists(p) else None


def a_exciton(d, env, sc, sigma=0.8, win=0.4, xgrid=None):
    dd = bse.restrict(d['data'], d['edges'], win, win)
    r = bse.solve_bse(dd, d['orb_atom'], d['tau'], d['cell'], scissor=sc, sigma=sigma,
                      exchange='grid' if xgrid else False, xgrid=xgrid, **env)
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
        xp = bse.load_xgrid(os.path.join(RUN, 'prim_rel_k30_x.pkl'), p['data'])
        xs = bse.load_xgrid(os.path.join(RUN, 'single_rel_x.pkl'), d['data'])
        hse = json.load(open(os.path.join(D, 'hse_levels.json')))['defects']['single_rel']
        RW = sys.argv[2] if len(sys.argv) > 2 else RUN.rstrip('/') + 'W'
        if os.path.exists(os.path.join(RW, 'single_rel_x.pkl')):
            dw = pickle.load(open(os.path.join(RW, 'single_rel.pkl'), 'rb'))
            pw = pickle.load(open(os.path.join(RW, 'prim_rel_k30.pkl'), 'rb'))
            xpw = bse.load_xgrid(os.path.join(RW, 'prim_rel_k30_x.pkl'), pw['data'])
            xsw = bse.load_xgrid(os.path.join(RW, 'single_rel_x.pkl'), dw['data'])
            ddw = bse.restrict(dw['data'], dw['edges'], BA.WIN_V, BA.WIN_C)
            locw = BA.localization(dict(dw, data=ddw), list(dw['removed']), dw['nx'])
            selw = BA.selection(ddw, locw, dw['edges'], BA.SMALL_V, BA.SMALL_C)
            shw = BA.level_shifts(ddw, locw, hse)
            ppw = bse.restrict(pw['data'], pw['edges'], BA.SMALL_V, BA.SMALL_C)
            for sig in (0.8, 0.5, 1.2):
                rp = bse.solve_bse(ppw, pw['orb_atom'], pw['tau'], pw['cell'], scissor=sc, sigma=sig,
                                   exchange='grid', xgrid=xpw, **HBN)
                sp, stp = bse.bse_sigma(rp, OM, eta=0.04)
                EA = float(rp['w'][np.nonzero(stp > 0.05 * stp.max())[0][0]])
                r = bse.solve_bse(ddw, dw['orb_atom'], dw['tau'], dw['cell'], scissor=sc, sigma=sig, emax=EA + 0.3,
                                  exchange='grid', xgrid=xsw, shift=shw, select=selw, dtype=np.complex64, **HBN)
                s, st = bse.bse_sigma(r, OM, eta=0.04)
                m = (OM > 0.15) & (OM < EA - 0.2)
                kap = float(np.trapezoid((s - sp)[m], OM[m]) * area)
                out.setdefault('sensitivity', []).append(dict(sigma=sig, A=EA, kappa=kap,
                                                              lowest_below_A=float(EA - r['w'].min())))
                print('sens', sig, round(EA, 3), round(kap, 1), round(EA - r['w'].min(), 3), flush=True)
                del r
    # 4. plane-wave cutoff of the transition densities (exchange term): 4 against 6 1/Angstrom
    g6 = os.path.join(RUN + '_g6', 'single_rel_x.pkl')
    if d is not None and p is not None and os.path.exists(g6):
        dd = bse.restrict(d['data'], d['edges'], 0.4, 0.4)
        loc = BA.localization(dict(d, data=dd), list(d['removed']), d['nx'])
        shift = BA.level_shifts(dd, loc, hse)
        EA, _, sp = a_exciton(p, HBN, sc, xgrid=xp)
        for name, xf in (('4', os.path.join(RUN, 'single_rel_x.pkl')), ('6', g6)):
            xg = bse.load_xgrid(xf, d['data'])
            r = bse.solve_bse(dd, d['orb_atom'], d['tau'], d['cell'], scissor=sc, emax=EA + 0.3,
                              exchange='grid', xgrid=xg, shift=shift, **HBN)
            s, st = bse.bse_sigma(r, OM, eta=0.04)
            m = (OM > 0.15) & (OM < EA - 0.2)
            mp = OM < EA - 0.1
            out.setdefault('gcut', {})[name] = dict(kappa=float(np.trapezoid((s - sp)[m], OM[m]) * area),
                                                    peak=float(OM[mp][np.argmax((s - sp)[mp])]),
                                                    lowest=float(r['w'].min()))
            print('gcut', name, out['gcut'][name])
            del r, xg
    json.dump(out, open(os.path.join(D, 'bse_checks.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

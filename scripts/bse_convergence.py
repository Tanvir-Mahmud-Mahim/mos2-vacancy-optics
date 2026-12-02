"""Convergence of the vacancy absorption with the size of the active space.

For the relaxed single vacancy (hBN parameters, HSE06 vacancy levels), the
absorption per vacancy kappa of the model Bethe-Salpeter equation is computed
with the screened attraction alone and with the exchange term from charges on
the atoms (fast; the grid-based exchange term is used for the final values),
for several active spaces: transitions that involve a vacancy state from WV
below the valence-band maximum to WC above the conduction-band minimum, the
other (band-to-band) transitions within SV and SC of the band edges.
Reads the run directory of bse_collect.py (window 1.6/0.6 eV);
writes data/bse_convergence.json.
"""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.dirname(__file__))
from mos2hamop import bse
import bse_analysis as BA

D = os.path.join(os.path.dirname(__file__), '..', 'data')
RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', '..', 'run', 'BSEW')
HBN = dict(eps=4.45, chi2d=34.0 / (2 * np.pi))
OM = np.linspace(0.05, 3.0, 591)
SPACES = [(0.4, 0.4, 0.4, 0.4), (0.8, 0.6, 0.4, 0.4), (1.2, 0.6, 0.4, 0.4), (1.6, 0.6, 0.4, 0.4),
          (1.2, 0.6, 0.6, 0.4), (1.2, 0.6, 0.8, 0.4), (1.2, 0.6, 0.4, 0.6)]


def main():
    d = pickle.load(open(os.path.join(RUN, 'single_rel.pkl'), 'rb'))
    p = pickle.load(open(os.path.join(RUN, 'prim_rel_k30.pkl'), 'rb'))
    hse = json.load(open(os.path.join(D, 'hse_levels.json')))['defects']['single_rel']
    gK = BA.direct_gap_K(p)
    sc = BA.GAP['hBN'] - gK
    area = abs(np.linalg.det(d['cell'][:2, :2]))
    out = []
    for wv, wc, sv, svc in SPACES:
        row = dict(vacancy_window=[wv, wc], band_window=[sv, svc])
        for name, ex in (('attraction', False), ('exchange_atoms', True)):
            pp = bse.restrict(p['data'], p['edges'], sv, svc)
            rp = bse.solve_bse(pp, p['orb_atom'], p['tau'], p['cell'], scissor=sc, exchange=ex, **HBN)
            sp, stp = bse.bse_sigma(rp, OM, eta=BA.ETA)
            EA = float(rp['w'][np.nonzero(stp > 0.05 * stp.max())[0][0]])
            dd = bse.restrict(d['data'], d['edges'], wv, wc)
            loc = BA.localization(dict(d, data=dd), list(d['removed']), d['nx'])
            sel = BA.selection(dd, loc, d['edges'], sv, svc)
            n = sum(int(x.sum()) for x in sel)
            r = bse.solve_bse(dd, d['orb_atom'], d['tau'], d['cell'], scissor=sc, emax=EA + 0.3, exchange=ex,
                              shift=BA.level_shifts(dd, loc, hse), select=sel,
                              dtype=np.complex64 if n > 7000 else complex, **HBN)
            s, _ = bse.bse_sigma(r, OM, eta=BA.ETA)
            m = (OM > 0.15) & (OM < EA - 0.2)
            row[name] = dict(kappa=float(np.trapezoid((s - sp)[m], OM[m]) * area), A=EA,
                             lowest_below_A=float(EA - r['w'].min()), transitions=n)
            del r
        out.append(row)
        print(row, flush=True)
    json.dump(out, open(os.path.join(D, 'bse_convergence.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

"""Zone-center defect levels of the top-bottom vacancy pair, unrelaxed and relaxed.

Levels are given relative to the valence-band maximum of the matching host
(unrelaxed or relaxed pristine layer). The four empty levels of the pair form
a lower and an upper pair; the splitting is the difference of their means.
Writes data/vert_levels.json.
"""
import os, json
import numpy as np

D = os.path.join(os.path.dirname(__file__), '..', 'data')
E = os.path.join(D, 'exact')


def edges(fn):
    e = np.load(fn)['eigs']
    return float(e[:, 12].max()), float(e[:, 13].min())


def levels(fn, vbm, cbm, lo=-0.15, hi=0.5):
    d = np.load(fn)
    ek = d['eigs'][0]
    ef = float(d['efermi'])
    occ = sorted(float(x - vbm) for x in ek if vbm + lo < x < ef)
    emp = sorted(float(x - vbm) for x in ek if ef < x < cbm + hi)
    return occ, emp


out = {}
for tag, host, f in [('unrelaxed', 'prim.npz', 'arr/pair_vert.npz'),
                     ('relaxed', 'check/prim_relaxed.npz', 'arr/pair_vert_relaxed.npz'),
                     ('single_unrelaxed', 'prim.npz', 'arr/single.npz'),
                     ('single_relaxed', 'check/prim_relaxed.npz', 'arr/single_relaxed.npz')]:
    vbm, cbm = edges(os.path.join(E, host))
    occ, emp = levels(os.path.join(E, f), vbm, cbm)
    r = dict(gap=cbm - vbm, occupied_near_vbm=occ, empty=emp)
    if tag in ('unrelaxed', 'relaxed'):
        defect = emp[:4]          # the four localized empty levels come first
        lower, upper = defect[:2], defect[2:4]
        r.update(lower=lower, upper=upper, splitting=float(np.mean(upper) - np.mean(lower)),
                 upper_minus_cbm=float(np.mean(upper) - (cbm - vbm)))
    out[tag] = r
    print(tag, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3)) for k, v in r.items()}))
json.dump(out, open(os.path.join(D, 'vert_levels.json'), 'w'), indent=1)

"""Negatively charged sulfur vacancy (5x5 cell, spin polarized) compared with the neutral one.

Reads data/exact/check/single_m1.npz (charge -1) and data/exact/arr/single.npz
(neutral, same cell and meshes), and writes data/charged.json with the
magnetic moment, the absorption per vacancy in the standard window, the
zone-center defect levels of each spin channel relative to the valence-band
maximum of the pristine layer, and the main peaks of the sub-gap spectrum.

The charged cell is periodic in all three directions with a uniform
compensating background, so its levels are aligned to the neutral cell
through the deep valence states (the average of the lowest 40 states at the
zone center), not through the vacuum level.
"""
import os, json
import numpy as np

D = os.path.join(os.path.dirname(__file__), '..', 'data')
E = os.path.join(D, 'exact')


def kappa(d, gap):
    o = d['omega']; m = (o > 0.15) & (o < gap - 0.2)
    return float(np.trapezoid(d['sigma'][m], o[m]) * float(d['area']) / len(d['removed']))


def main():
    p = np.load(os.path.join(E, 'prim.npz'))['eigs']
    vbm, cbm = float(p[:, 12].max()), float(p[:, 13].min())
    gap = cbm - vbm
    neu = np.load(os.path.join(E, 'arr', 'single.npz'))
    chg = np.load(os.path.join(E, 'check', 'single_m1.npz'), allow_pickle=True)
    # alignment: shift the charged levels so that the deep states match the neutral ones
    shift = float(np.mean(np.sort(neu['eigs'][0])[:40]) - np.mean(np.sort(chg['eigs'][0])[:40]))
    ef = float(chg['efermi']) + shift
    out = dict(magmom=float(chg['magmom']), kappa_charged=kappa(chg, gap), kappa_neutral=kappa(neu, gap),
               alignment_shift=shift)
    out['ratio'] = out['kappa_charged'] / out['kappa_neutral']
    lev = {}
    for tag, key in (('up', 'eigs'), ('down', 'eigs_dn')):
        e = np.asarray(chg[key][0]) + shift
        sel = e[(e > vbm - 0.1) & (e < cbm + 0.1)]
        lev[tag] = [dict(e=float(x - vbm), occupied=bool(x < ef)) for x in sorted(sel)]
    out['levels'] = lev
    # empty-level pair of each spin channel (two lowest states above 1 eV), averaged over the k-points
    pair = {}
    for tag, key in (('up', 'eigs'), ('down', 'eigs_dn')):
        e = np.asarray(chg[key]) + shift - vbm
        pair[tag] = float(np.mean([np.sort(ek[ek > 1.0])[:2].mean() for ek in e]))
    out['defect_pair_up'] = pair['up']; out['defect_pair_down'] = pair['down']
    out['spin_splitting'] = pair['down'] - pair['up']
    # lowest conduction-band state of the spin-up channel, relative to the spin-up defect pair
    eu = np.asarray(chg['eigs']) + shift - vbm
    cb_up = float(min(np.sort(ek[ek > 1.0])[2] for ek in eu))
    out['up_defect_to_cb'] = cb_up - pair['up']
    out['fermi_minus_vbm'] = ef - vbm
    o = chg['omega']; s = chg['sigma'] * float(chg['area'])
    m = (o > 0.15) & (o < gap - 0.2)
    pk = [i for i in range(1, len(o) - 1) if m[i] and s[i] > s[i - 1] and s[i] >= s[i + 1] and s[i] > 0.1 * s[m].max()]
    out['peaks'] = [dict(omega=float(o[i]), height=float(s[i])) for i in pk]
    sn = neu['sigma'] * float(neu['area'])
    pkn = [i for i in range(1, len(o) - 1) if m[i] and sn[i] > sn[i - 1] and sn[i] >= sn[i + 1] and sn[i] > 0.1 * sn[m].max()]
    out['peaks_neutral'] = [dict(omega=float(o[i]), height=float(sn[i])) for i in pkn]
    # absorption below 0.8 eV, where the neutral vacancy does not absorb
    lo = (o > 0.15) & (o < 0.8)
    out['a_low_charged'] = float(np.trapezoid(chg['sigma'][lo], o[lo]) * float(chg['area']))
    out['a_low_neutral'] = float(np.trapezoid(neu['sigma'][lo], o[lo]) * float(neu['area']))
    out['low_fraction'] = out['a_low_charged'] / out['kappa_charged']
    json.dump(out, open(os.path.join(D, 'charged.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'levels'}, indent=1))
    for tag in lev:
        print(tag, [(round(x['e'], 3), 'o' if x['occupied'] else 'e') for x in lev[tag]])


if __name__ == '__main__':
    main()

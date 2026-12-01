"""Vacancy arrangement and random displacements at fixed vacancy count.

Reads the 5x5 runs of the controlled series (exact optics) and the
pristine primitive reference, and writes data/arrangement.json with, for
each structure: the number of vacancies, the closest vacancy-vacancy
distance (minimum image), the rattle amplitude, the sub-gap absorption
A_sub, the absorption per vacancy kappa = A_sub * A_cell / n_v, its ratio
to the isolated vacancy in the same cell, and the in-gap levels at the
zone center relative to the pristine valence-band maximum.
"""
import os, sys, json, glob
import numpy as np

RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'data', 'exact')
REF = sys.argv[2] if len(sys.argv) > 2 else RUN
OUT = os.path.join(os.path.dirname(__file__), '..', 'data', 'arrangement.json')


def nocc(numbers):
    return int(round((14 * (numbers == 42).sum() + 6 * (numbers == 16).sum()) / 2))


def min_vac_distance(d):
    """Closest distance between removed sulfur sites (minimum image)."""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
    from mos2hamop.structures import supercell
    rem = list(d['removed'])
    if len(rem) < 2:
        return None
    at = supercell(int(d['nx']), int(d['nx']))
    cell = at.cell.array; pos = at.positions
    best = 1e9
    for i in range(len(rem)):
        for j in range(i + 1, len(rem)):
            for m1 in (-1, 0, 1):
                for m2 in (-1, 0, 1):
                    best = min(best, np.linalg.norm(pos[rem[j]] + m1 * cell[0] + m2 * cell[1] - pos[rem[i]]))
    return float(best)


def main():
    def edges(fn):
        p = np.load(fn); e = p['eigs']; n = nocc(p['numbers'])
        return float(e[:, n - 1].max()), float(e[:, n].min())
    vbm0, cbm0 = edges(os.path.join(REF, 'prim.npz'))
    relf = os.path.join(REF, 'check', 'prim_relaxed.npz')
    vbmr, cbmr = edges(relf) if os.path.exists(relf) else (vbm0, cbm0)
    gap = cbm0 - vbm0
    rows = {}
    for f in sorted(glob.glob(os.path.join(RUN, '*.npz'))):
        name = os.path.basename(f)[:-4]
        d = np.load(f)
        # relaxed structures are integrated with the gap of the relaxed host
        vbm, cbm = (vbmr, cbmr) if 'relaxed' in name else (vbm0, cbm0)
        gap = cbm - vbm
        o = d['omega']; m = (o > 0.15) & (o < gap - 0.2)
        A = float(np.trapezoid(d['sigma'][m], o[m]))
        meta = json.loads(str(d['meta']))
        nv = len(d['removed'])
        ek = d['eigs'][0]                       # zone center (first mesh point)
        lev = [float(x - vbm) for x in ek if vbm + 0.05 < x < cbm - 0.02]
        rows[name] = dict(name=name, nvac=nv, rattle=float(meta.get('rattle', 0.0)),
                          dmin=min_vac_distance(d), a_sub=A,
                          kappa=(A * float(d['area']) / nv) if nv else 0.0,
                          a_sub_proj=float(np.trapezoid(d['sigma_proj'][m], o[m])),
                          levels_gamma=lev, efermi_minus_vbm=float(d['efermi']) - vbm)
    k1 = rows['single']['kappa'] if 'single' in rows else None
    kr = rows['single_relaxed']['kappa'] if 'single_relaxed' in rows else None
    for name, r in rows.items():
        ref = kr if ('relaxed' in name and name != 'single_relaxed') else k1
        r['ratio'] = (r['kappa'] / ref) if (ref and r['nvac']) else None
        print(f"{r['name']:16s} nv={r['nvac']} rattle={r['rattle']:.2f} dmin={r['dmin']} "
              f"A_sub={r['a_sub']:.4f} kappa={r['kappa']:.2f} ratio={r['ratio']} "
              f"levels={[round(x, 2) for x in r['levels_gamma']]}")
    gap = cbm0 - vbm0; vbm, cbm = vbm0, cbm0
    json.dump(dict(vbm=vbm, cbm=cbm, gap=gap, kappa_single=k1, kappa_single_relaxed=kr,
                   gap_relaxed=cbmr - vbmr, rows=rows),
              open(OUT, 'w'), indent=1)
    print('wrote', OUT)


if __name__ == '__main__':
    main()

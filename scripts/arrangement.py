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
    p = np.load(os.path.join(REF, 'prim.npz'))
    e = p['eigs']; n = nocc(p['numbers'])
    vbm, cbm = float(e[:, n - 1].max()), float(e[:, n].min()); gap = cbm - vbm
    rows = {}
    for f in sorted(glob.glob(os.path.join(RUN, '*.npz'))):
        name = os.path.basename(f)[:-4]
        d = np.load(f)
        o = d['omega']; m = (o > 0.15) & (o < gap - 0.2)
        A = float(np.trapezoid(d['sigma'][m], o[m]))
        meta = json.loads(str(d['meta']))
        nv = len(d['removed'])
        ek = d['eigs'][0]                       # zone center (first mesh point)
        lev = [float(x - vbm) for x in ek if vbm + 0.05 < x < cbm - 0.05]
        rows[name] = dict(name=name, nvac=nv, rattle=float(meta.get('rattle', 0.0)),
                          dmin=min_vac_distance(d), a_sub=A,
                          kappa=(A * float(d['area']) / nv) if nv else 0.0,
                          a_sub_proj=float(np.trapezoid(d['sigma_proj'][m], o[m])),
                          levels_gamma=lev, efermi_minus_vbm=float(d['efermi']) - vbm)
    k1 = rows['single']['kappa'] if 'single' in rows else None
    for r in rows.values():
        r['ratio'] = (r['kappa'] / k1) if (k1 and r['nvac']) else None
        print(f"{r['name']:16s} nv={r['nvac']} rattle={r['rattle']:.2f} dmin={r['dmin']} "
              f"A_sub={r['a_sub']:.4f} kappa={r['kappa']:.2f} ratio={r['ratio']} "
              f"levels={[round(x, 2) for x in r['levels_gamma']]}")
    json.dump(dict(vbm=vbm, cbm=cbm, gap=gap, kappa_single=k1, rows=rows),
              open(OUT, 'w'), indent=1)
    print('wrote', OUT)


if __name__ == '__main__':
    main()

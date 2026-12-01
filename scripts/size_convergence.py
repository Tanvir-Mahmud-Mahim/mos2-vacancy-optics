"""Supercell-size convergence of a single sulfur vacancy (exact optics).

Reads the runs written by exact_optics_run.py for the pristine primitive
cell (prim) and single top-layer vacancies in NxN supercells (v1_N<N>), and
reports for each N:
  * the vacancy-vacancy distance L = N a (periodic images),
  * the in-gap defect levels relative to the pristine valence-band maximum,
    and the width of each defect band over the Brillouin-zone mesh
    (a direct measure of the coupling between periodic images),
  * the sub-gap absorption A_sub and the absorption per vacancy,
    kappa = A_sub * A_cell / n_vac  (units e^2/4hbar * eV * A^2), which is
    independent of cell size once the vacancies no longer interact.
Writes data/size_convergence.json.
"""
import os, sys, json, glob
import numpy as np

RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'data', 'exact')
OUT = os.path.join(os.path.dirname(__file__), '..', 'data', 'size_convergence.json')
A_LATT = 3.184


def nocc(numbers):
    return int(round((14 * (numbers == 42).sum() + 6 * (numbers == 16).sum()) / 2))


def pristine_edges(run):
    p = np.load(os.path.join(run, 'prim.npz'))
    e = p['eigs']; n = nocc(p['numbers'])
    return float(e[:, n - 1].max()), float(e[:, n].min()), p


def a_sub(omega, sig, gap):
    m = (omega > 0.15) & (omega < gap - 0.2)
    return float(np.trapezoid(sig[m], omega[m]))


def main():
    vbm, cbm, p = pristine_edges(RUN)
    gap = cbm - vbm
    rows = []
    for f in sorted(glob.glob(os.path.join(RUN, 'v1_N*.npz')), key=lambda s: int(s.split('_N')[-1][:-4])):
        d = np.load(f)
        N = int(d['nx']); n = nocc(d['numbers'])
        e = d['eigs']
        # align: the supercell keeps the same vacuum reference; use pristine edges
        ingap = []
        for b in range(e.shape[1]):
            band = e[:, b]
            if band.min() > vbm + 0.05 and band.max() < cbm - 0.05:
                ingap.append(band)
        levels = [dict(mean=float(b.mean() - vbm), width=float(b.max() - b.min()),
                       occupied=bool(np.mean(b) < float(d['efermi'])))
                  for b in ingap]
        A = a_sub(d['omega'], d['sigma'], gap)
        rows.append(dict(N=N, L=N * A_LATT, natoms=int(len(d['numbers'])),
                         kopt=int(d['kopt']), area=float(d['area']),
                         a_sub=A, kappa=A * float(d['area']),
                         a_sub_proj=a_sub(d['omega'], d['sigma_proj'], gap),
                         levels=levels, efermi_minus_vbm=float(d['efermi']) - vbm))
        print(f"N={N} L={N*A_LATT:5.1f} A  A_sub={A:.4f}  kappa={A*float(d['area']):8.2f}  "
              f"levels(eV above VBM, width): " +
              ', '.join(f"{l['mean']:.2f}({l['width']*1e3:.0f} meV)" for l in levels))
    json.dump(dict(vbm=vbm, cbm=cbm, gap=gap, rows=rows), open(OUT, 'w'), indent=1)
    print('pristine gap', round(gap, 3), 'eV; wrote', OUT)


if __name__ == '__main__':
    main()

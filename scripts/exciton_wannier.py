"""Effective masses at K and the 1s exciton of the Wannier model (check of the model BSE).

1. Computes the electron and hole masses at K of the relaxed pristine layer
   from the GPAW (dzp, PBE) bands by finite differences (isotropic average).
2. Solves the 2D Wannier equation with the Rytova-Keldysh interaction
   W(q) = 2 pi e^2 / (q (eps + r0 q)), r0 = 2 pi chi2d, for the 1s binding
   energy, for the parameter sets used in the model BSE.
Writes data/exciton_wannier.json.
"""
import os, sys, json
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import struve, y0
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from mos2hamop.structures import make_structure

D = os.path.join(os.path.dirname(__file__), '..', 'data')
E2 = 14.399645
HB2M = 3.80998212  # hbar^2 / (2 m0) in eV Angstrom^2


def masses():
    from gpaw import GPAW, FermiDirac
    atoms, _ = make_structure(1, 1)
    atoms.positions = np.load(os.path.join(D, 'exact', 'check', 'prim_relaxed.npz'))['positions']
    calc = GPAW(mode='lcao', basis='dzp', xc='PBE', h=0.24, kpts={'size': (12, 12, 1), 'gamma': True},
                occupations=FermiDirac(0.01), symmetry='off', txt=None)
    atoms.calc = calc
    atoms.get_potential_energy()
    cell = atoms.cell.array
    B = 2 * np.pi * np.linalg.inv(cell).T
    # K point: the corner of the zone with the smallest direct gap on a fine scan
    cands = [np.array([1 / 3, 1 / 3, 0]), np.array([1 / 3, 2 / 3, 0]), np.array([2 / 3, 1 / 3, 0])]
    dk = 0.01  # 1/Angstrom
    ks = []
    for c in cands:
        kc = c @ B
        for d in ([0, 0], [dk, 0], [-dk, 0], [0, dk], [0, -dk]):
            ks.append(kc + np.array([d[0], d[1], 0.0]))
    ks = np.array(ks)
    c2 = calc.fixed_density(kpts=ks @ np.linalg.inv(B), symmetry='off', txt=None)
    e = np.array([c2.get_eigenvalues(kpt=i) for i in range(len(ks))])
    res = []
    for j in range(3):
        b = e[5 * j:5 * j + 5]
        gap = b[0, 13] - b[0, 12]
        out = {}
        for n, tag in ((12, 'hole'), (13, 'electron')):
            curv = (b[1:, n].sum() - 4 * b[0, n]) / dk ** 2 / 2.0     # average d2E/dk2 over x and y
            out[tag] = abs(HB2M * 2 / curv)
        res.append(dict(k=cands[j].tolist(), gap=float(gap), **out))
    best = min(res, key=lambda r: r['gap'])
    me, mh = best['electron'], best['hole']
    return dict(points=res, me=me, mh=mh, mu=me * mh / (me + mh), gap_K=best['gap'])


def keldysh_r(r, eps, r0):
    x = eps * r / r0
    return np.pi * E2 / (2 * r0) * (struve(0, x) - y0(x))


def binding_1s(mu, eps, r0, rmax=400.0, n=40000):
    """Lowest two s levels of -hbar^2/(2 mu) (1/r) d/dr (r dR/dr) + V(r).

    Flux (finite-volume) discretization on r_i = (i - 1/2) h, symmetrized with
    u_i = sqrt(r_i) R_i; the flux through r = 0 vanishes.
    """
    h = rmax / n
    r = (np.arange(n) + 0.5) * h
    rp = r + 0.5 * h                      # r_{i+1/2}
    rm = r - 0.5 * h                      # r_{i-1/2} (0 for i = 0)
    t = HB2M / mu
    diag = t * (rp + rm) / (r * h ** 2) - keldysh_r(r, eps, r0)
    off = -t * rp[:-1] / (h ** 2 * np.sqrt(r[:-1] * r[1:]))
    w = eigh_tridiagonal(diag, off, select='i', select_range=(0, 1), eigvals_only=True)
    return float(-w[0]), float(-w[1])


def main():
    m = masses()
    print('masses', json.dumps(m, indent=1))
    sets = {'hBN (Goryca et al.)': dict(eps=4.45, r0=34.0),
            'free-standing (Berkelbach et al., DFT)': dict(eps=1.0, r0=2 * np.pi * 6.6),
            'free-standing (Berkelbach et al., GW)': dict(eps=1.0, r0=2 * np.pi * 5.0)}
    out = dict(masses=m, wannier={})
    for name, p in sets.items():
        eb, e2s = binding_1s(m['mu'], p['eps'], p['r0'])
        eb_ref, _ = binding_1s(0.275 if 'hBN' in name else 0.25, p['eps'], p['r0'])
        out['wannier'][name] = dict(**p, mu=m['mu'], Eb_1s=eb, Eb_2s=e2s, Eb_1s_reference_mass=eb_ref)
        print(name, p, 'Eb(1s)', round(eb, 3), 'Eb(2s)', round(e2s, 3), 'with literature mass', round(eb_ref, 3))
    json.dump(out, open(os.path.join(D, 'exciton_wannier.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

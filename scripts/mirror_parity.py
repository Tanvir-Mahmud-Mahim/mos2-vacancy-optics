"""Mirror parity of the near-gap states of a structure with a horizontal mirror plane.

The top-and-bottom vacancy pair keeps the mirror plane of the MoS2 layer
(z -> -z through the molybdenum plane). Light polarized in the plane of the
layer only connects states with the same mirror parity. This script computes,
at the zone center, the parity <psi|M|psi> of every state within 1 eV of the
gap and the in-plane optical matrix elements between the defect states, and
writes them to a JSON file.

Usage: python mirror_parity.py NX KSCF SITES OUTJSON [POSITIONS_NPZ HOST_NPZ]
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from mos2hamop.structures import make_structure
from mos2hamop import optics_exact as OX

# sign of the real spherical harmonics of GPAW under z -> -z, in GPAW's order
# l=1: y, z, x;  l=2: xy, yz, 3z^2-r^2, xz, x^2-y^2
SIGN = {0: [1], 1: [1, -1, 1], 2: [1, -1, 1, -1, 1], 3: [-1, 1, -1, 1, -1, 1, -1]}


def mirror_matrix(atoms, setups):
    """Matrix P with phi_mu(M r) = sum_nu P[nu, mu] phi_nu(r)."""
    pos = atoms.positions; cell = atoms.cell.array
    zm = pos[atoms.numbers == 42, 2].mean()
    start, ls = [], []
    M = 0
    for a, setup in enumerate(setups):
        start.append(M)
        l_j = [phit.get_angular_momentum_number() for phit in setup.basis_functions_J]
        ls.append(l_j)
        M += sum(2 * l + 1 for l in l_j)
        assert sum(2 * l + 1 for l in l_j) == setup.nao
    P = np.zeros((M, M))
    for a in range(len(atoms)):
        target = pos[a].copy(); target[2] = 2 * zm - target[2]
        d = [np.linalg.norm(((((pos[b] - target) @ np.linalg.inv(cell)) + 0.5) % 1 - 0.5) @ cell)
             for b in range(len(atoms))]
        b = int(np.argmin(d))
        assert d[b] < 1e-3, 'structure has no mirror plane'
        i, j = start[a], start[b]
        for l in ls[a]:
            for m, sg in enumerate(SIGN[l]):
                P[j + m, i + m] = sg
            i += 2 * l + 1; j += 2 * l + 1
    return P


def main():
    nx, kscf, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[4]
    sites = [int(x) for x in sys.argv[3].split(',')]
    from gpaw import GPAW, FermiDirac
    atoms, meta = make_structure(nx, nx, sites=sites)
    if len(sys.argv) > 5:
        atoms.positions = np.load(sys.argv[5])['positions']
    calc = GPAW(mode='lcao', basis='dzp', xc='PBE', h=0.24,
                kpts={'size': (kscf, kscf, 1), 'gamma': True},
                occupations=FermiDirac(0.01), symmetry='off', txt=None)
    atoms.calc = calc
    atoms.get_potential_energy()
    ef = calc.get_fermi_level()
    if len(sys.argv) > 6:
        e = np.load(sys.argv[6])['eigs']; vbm = float(e[:, 12].max()); cbm = float(e[:, 13].min())
    else:
        sc = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'data', 'size_convergence.json')))
        p = np.load(os.path.join(os.path.dirname(__file__), '..', 'data', 'exact', 'prim.npz'))['eigs']
        vbm, cbm = float(p[:, 12].max()), float(p[:, 13].min())
    P = mirror_matrix(atoms, calc.wfs.setups)
    kd = OX.exact_k_data(calc, np.array([[0.0, 0.0, 0.0]]))[0]
    e, c = OX.solve(kd['H'], kd['S'])
    S = kd['S']
    par = np.real(np.einsum('mn,mn->n', c.conj(), S @ (P @ c)))
    sel = np.nonzero((e > vbm - 1.0) & (e < cbm + 1.0))[0]
    # in-plane velocity matrix elements |<n|dH/dk - E dS/dk|m>|^2 summed over x, y
    Em = 0.5 * (e[:, None] + e[None, :])
    A2 = 0.0
    for dH, dS in zip(kd['dH'], kd['dS']):
        Mx = c[:, sel].conj().T @ dH @ c[:, sel] - Em[np.ix_(sel, sel)] * (c[:, sel].conj().T @ dS @ c[:, sel])
        A2 = A2 + np.abs(Mx) ** 2
    res = dict(nx=nx, sites=sites, vbm=vbm, cbm=cbm, efermi=ef,
               states=[dict(e_minus_vbm=float(e[n] - vbm), parity=float(par[n]), occupied=bool(e[n] < ef))
                       for n in sel],
               a2=A2.tolist())
    json.dump(res, open(out, 'w'), indent=1)
    for st in res['states']:
        if -0.4 < st['e_minus_vbm'] < (cbm - vbm) + 0.4:
            print(f"{st['e_minus_vbm']:7.3f}  parity {st['parity']:+.3f}  {'occ' if st['occupied'] else 'empty'}")


if __name__ == '__main__':
    main()

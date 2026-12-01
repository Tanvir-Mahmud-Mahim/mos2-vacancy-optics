"""Two checks on one sulfur vacancy in a 4x4 cell.

(1) Broadening: A_sub for Gaussian widths of 0.04, 0.08, and 0.12 eV,
    from the same transitions (6x6 optics mesh, as in the size series).
(2) Spin: a spin-polarized calculation started with magnetic moments on
    the three Mo atoms next to the vacancy; reports the final moment and
    the energy difference to the non-spin-polarized solution.
Writes data/eta_spin_checks.json.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from mos2hamop.structures import make_structure
from mos2hamop import optics_exact as OX

KB = 8.617333262e-5
D = os.path.join(os.path.dirname(__file__), '..', 'data')


def main():
    from gpaw import GPAW, FermiDirac
    sc = json.load(open(os.path.join(D, 'size_convergence.json')))
    gap = sc['gap']
    atoms, _ = make_structure(4, 4, sites=[31])
    kw = dict(mode='lcao', basis='dzp', xc='PBE', h=0.24, kpts={'size': (2, 2, 1), 'gamma': True},
              occupations=FermiDirac(0.01), symmetry='off', txt=None)
    calc = GPAW(**kw); atoms.calc = calc
    e_nsp = atoms.get_potential_energy()
    ef = calc.get_fermi_level()
    v = calc.get_electrostatic_potential().mean(axis=(0, 1)); vv = 0.5 * (v[2] + v[-3])
    area = float(abs(np.linalg.det(atoms.cell.array[:2, :2])))
    dE_all, w_all = [], []
    kpts = OX.kgrid(6, 6)
    for k in kpts:
        kd = OX.exact_k_data(calc, np.array([k]))[0]
        e, c = OX.solve(kd['H'], kd['S'])
        f = 1.0 / (1.0 + np.exp(np.clip((e - ef) / (KB * 300.0), -60, 60)))
        dE = e[None, :] - e[:, None]; df = f[:, None] - f[None, :]
        Em = 0.5 * (e[:, None] + e[None, :]); A2 = 0.0
        for dH, dS in zip(kd['dH'], kd['dS']):
            M = c.conj().T @ dH @ c - Em * (c.conj().T @ dS @ c)
            A2 = A2 + 0.5 * np.abs(M) ** 2
        sel = (dE > 1e-3) & (np.abs(df) > 1e-12) & (dE < 3.5)
        dE_all.append(dE[sel]); w_all.append((df * A2)[sel] / dE[sel])
    dE_all = np.concatenate(dE_all); w_all = np.concatenate(w_all)
    om = np.linspace(0.05, 3.0, 119); win = (om > 0.15) & (om < gap - 0.2)
    res = {'a_sub': {}}
    for eta in (0.04, 0.08, 0.12):
        g = np.exp(-0.5 * ((dE_all[None, :] - om[:, None]) / eta) ** 2) / (eta * np.sqrt(2 * np.pi))
        sig = (g * w_all[None, :]).sum(1) / len(kpts) * 2 * 4 * np.pi / area
        res['a_sub'][f'{eta}'] = float(np.trapezoid(sig[win], om[win]))
    # spin-polarized
    pos = atoms.positions; vac_ref = make_structure(4, 4)[0].positions[31]
    mo = [i for i in range(len(atoms)) if atoms.numbers[i] == 42]
    m0 = np.zeros(len(atoms))
    dist = [np.linalg.norm(((pos[i] - vac_ref) @ np.linalg.inv(atoms.cell.array) + 0.5) % 1 - 0.5) for i in mo]
    for i in np.array(mo)[np.argsort(dist)[:3]]:
        m0[i] = 1.0
    atoms.set_initial_magnetic_moments(m0)
    calc2 = GPAW(**{**kw, 'spinpol': True}); atoms.calc = calc2
    e_sp = atoms.get_potential_energy()
    res['spin_total_moment'] = float(calc2.get_magnetic_moment())
    res['spin_energy_minus_nonspin_meV'] = float((e_sp - e_nsp) * 1e3)
    json.dump(res, open(os.path.join(D, 'eta_spin_checks.json'), 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

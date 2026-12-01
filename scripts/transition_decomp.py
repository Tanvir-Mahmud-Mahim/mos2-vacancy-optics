"""Split the sub-gap absorption of one vacancy into transition classes.

Each transition n -> m is labelled by where its two states lie relative to
the pristine band edges (vacuum aligned): valence band (V), in-gap defect
state (D), or conduction band (C). The conductivity is computed exactly as
in optics_exact.sigma and accumulated per class, then integrated over the
sub-gap window of Eq. (A_sub).

Usage: python transition_decomp.py NX KSCF KOPT SITE OUTJSON
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from mos2hamop.structures import make_structure
from mos2hamop import optics_exact as OX

KB = 8.617333262e-5
OMEGA = np.linspace(0.05, 3.0, 119)
ETA = 0.08
SC = json.load(open(os.path.join(os.path.dirname(__file__), '..', 'data', 'size_convergence.json')))
VBM, CBM = SC['vbm'], SC['cbm']


def label(e):
    return np.where(e <= VBM + 0.05, 'V', np.where(e >= CBM - 0.05, 'C', 'D'))


def main():
    nx, kscf, kopt, site, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    from gpaw import GPAW, FermiDirac
    atoms, meta = make_structure(nx, nx, sites=[site])
    calc = GPAW(mode='lcao', basis='dzp', xc='PBE', h=0.24,
                kpts={'size': (kscf, kscf, 1), 'gamma': True},
                occupations=FermiDirac(0.01), symmetry='off', txt=None)
    atoms.calc = calc
    atoms.get_potential_energy()
    ef = calc.get_fermi_level()
    v = calc.get_electrostatic_potential().mean(axis=(0, 1))
    v_vac = 0.5 * (v[2] + v[-3])
    mu = ef - v_vac
    area = float(abs(np.linalg.det(atoms.cell.array[:2, :2])))
    classes = {}
    kpts = OX.kgrid(kopt, kopt)
    for k in kpts:
        kd = OX.exact_k_data(calc, np.array([k]))[0]
        e, c = OX.solve(kd['H'], kd['S'])
        e = e - v_vac
        lab = label(e)
        f = 1.0 / (1.0 + np.exp(np.clip((e - mu) / (KB * 300.0), -60, 60)))
        dE = e[None, :] - e[:, None]
        df = f[:, None] - f[None, :]
        Em = 0.5 * (e[:, None] + e[None, :])
        A2 = 0.0
        for dH, dS in zip(kd['dH'], kd['dS']):
            M = c.conj().T @ dH @ c - (Em + v_vac) * (c.conj().T @ dS @ c)
            A2 = A2 + 0.5 * np.abs(M) ** 2
        sel = (dE > 1e-3) & (np.abs(df) > 1e-12)
        ii, jj = np.nonzero(sel)
        wgt = (df * A2)[sel] / dE[sel]
        dEs = dE[sel]
        tags = np.char.add(lab[ii], lab[jj])
        for t in np.unique(tags):
            m = tags == t
            g = np.exp(-0.5 * ((dEs[m][None, :] - OMEGA[:, None]) / ETA) ** 2) / (ETA * np.sqrt(2 * np.pi))
            classes.setdefault(str(t), np.zeros_like(OMEGA))
            classes[str(t)] += (g * wgt[m][None, :]).sum(1) / len(kpts)
        del kd
    fac = 2.0 * 4.0 * np.pi / area
    gap = CBM - VBM
    win = (OMEGA > 0.15) & (OMEGA < gap - 0.2)
    res = {t: float(np.trapezoid(s[win] * fac, OMEGA[win])) for t, s in classes.items()}
    tot = sum(res.values())
    print('A_sub total', round(tot, 4), {t: round(v / tot, 3) for t, v in sorted(res.items())})
    json.dump(dict(nx=nx, kopt=kopt, a_sub_total=tot, a_sub_by_class=res,
                   kappa=tot * area, omega=OMEGA.tolist(),
                   spectra={t: (s * fac).tolist() for t, s in classes.items()}),
              open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()

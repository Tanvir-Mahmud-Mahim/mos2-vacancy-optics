"""Split the sub-gap absorption of one vacancy into transition classes.

Each transition n -> m is labelled by the character of its two states:
defect state (D) if more than 25% of the state (Mulliken weight) lies on the
molybdenum atoms bonded to the removed sulfur atoms and it lies between
0.15 eV below the valence-band maximum and 0.3 eV above the conduction-band
minimum, otherwise valence band
(V, below the Fermi level) or conduction band (C, above it). A localized
state that has moved into a band is therefore still counted as a defect
state. The energy of every defect state at each k-point is also stored. The conductivity is computed exactly as
in optics_exact.sigma and accumulated per class, then integrated over the
sub-gap window of Eq. (A_sub).

Usage: python transition_decomp.py NX KSCF KOPT SITES OUTJSON [POSITIONS_NPZ HOST_NPZ]
SITES: one index or a comma-separated list. POSITIONS_NPZ: start from stored
(e.g. relaxed) positions. HOST_NPZ: primitive-cell run that defines the band
edges (default: the unrelaxed host of size_convergence.json).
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


WLOC = 0.25


EWIN = (-0.15, 0.3)   # defect states must also lie between VBM-0.15 eV and CBM+0.3 eV


def label(e, w, mu):
    d = (w > WLOC) & (e > VBM + EWIN[0]) & (e < CBM + EWIN[1])
    return np.where(d, 'D', np.where(e < mu, 'V', 'C'))


def main():
    global VBM, CBM
    nx, kscf, kopt, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[5]
    sites = [int(x) for x in sys.argv[4].split(',')]
    from gpaw import GPAW, FermiDirac
    atoms, meta = make_structure(nx, nx, sites=sites)
    from mos2hamop.structures import supercell
    ref = supercell(nx, nx)
    vpos = ref.positions[sorted(sites)]
    if len(sys.argv) > 6:
        atoms.positions = np.load(sys.argv[6])['positions']
    if len(sys.argv) > 7:
        h = np.load(sys.argv[7]); e = h['eigs']
        VBM, CBM = float(e[:, 12].max()), float(e[:, 13].min())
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
    # orbitals of the Mo atoms bonded to the removed S atoms (minimum image)
    cell = atoms.cell.array
    near = []
    for a in range(len(atoms)):
        if atoms.numbers[a] != 42:
            continue
        for p in vpos:
            dmin = min(np.linalg.norm(atoms.positions[a] + i * cell[0] + j * cell[1] - p)
                       for i in (-1, 0, 1) for j in (-1, 0, 1))
            if dmin < 2.8:
                near.append(a); break
    orb = []
    M = 0
    for a, setup in enumerate(calc.wfs.setups):
        if a in near:
            orb += list(range(M, M + setup.nao))
        M += setup.nao
    orb = np.array(orb)
    levels = []
    states = []
    trans = []
    classes = {}
    kpts = OX.kgrid(kopt, kopt)
    for k in kpts:
        kd = OX.exact_k_data(calc, np.array([k]))[0]
        e, c = OX.solve(kd['H'], kd['S'])
        e = e - v_vac
        Sc = kd['S'] @ c
        w = np.real(np.sum(c[orb].conj() * Sc[orb], axis=0))
        lab = label(e, w, mu)
        levels.append([float(x) for x in e[lab == 'D']])
        near_gap = (e > VBM - 1.0) & (e < CBM + 1.0)
        states.append(dict(e=e[near_gap].tolist(), w=w[near_gap].tolist()))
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
        keep = dEs < 2.0
        trans.append(dict(e_i=e[ii][keep].tolist(), e_j=e[jj][keep].tolist(), w_i=w[ii][keep].tolist(),
                          w_j=w[jj][keep].tolist(), weight=wgt[keep].tolist()))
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
    st = states[0]
    print('first k, states near gap (E-VBM, weight):',
          [(round(a - VBM, 3), round(b, 2)) for a, b in zip(st['e'], st['w']) if VBM - 0.6 < a < CBM + 0.4])
    print('near Mo atoms', near, 'defect levels above VBM (first k):', [round(x - VBM, 3) for x in levels[0]])
    json.dump(dict(nx=nx, kopt=kopt, sites=sites, vbm=VBM, cbm=CBM, a_sub_total=tot, a_sub_by_class=res,
                   near_mo=near, defect_levels=levels, mu=mu, states=states, transitions=trans, fac=fac,
                   kappa=tot * area, omega=OMEGA.tolist(),
                   spectra={t: (s * fac).tolist() for t, s in classes.items()}),
              open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()

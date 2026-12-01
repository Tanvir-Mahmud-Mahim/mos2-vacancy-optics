"""Collect the single-particle input of the model Bethe-Salpeter calculation.

Usage: python bse_collect.py NAME NX KSCF KOPT '<json>' OUTDIR [WIN_V WIN_C]

The json argument takes "sites" (removed sulfur atoms), optionally
"positions_npz" (stored, e.g. relaxed, positions) and "host" ("unrelaxed" or
"relaxed", which pristine layer defines the band edges). Active states are
those between WIN_V eV below the valence-band maximum and WIN_C eV above the
conduction-band minimum of the pristine layer (default 1.0 and 1.0), aligned
through the vacuum level. Writes OUTDIR/NAME.pkl.
"""
import os, sys, json, pickle, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from mos2hamop.structures import make_structure
from mos2hamop import optics_exact as OX
from mos2hamop import bse

D = os.path.join(os.path.dirname(__file__), '..', 'data')


def host_edges(kind):
    if kind == 'relaxed':
        p = np.load(os.path.join(D, 'exact', 'check', 'prim_relaxed.npz'))
        e = p['eigs'] - float(p['v_vac'])
        return float(e[:, 12].max()), float(e[:, 13].min())
    sc = json.load(open(os.path.join(D, 'size_convergence.json')))
    return sc['vbm'], sc['cbm']


def main():
    name, nx, kscf, kopt, kw, outdir = sys.argv[1:7]
    win = (float(sys.argv[7]), float(sys.argv[8])) if len(sys.argv) > 8 else (1.0, 1.0)
    nx, kscf, kopt = int(nx), int(kscf), int(kopt)
    kw = json.loads(kw)
    os.makedirs(outdir, exist_ok=True)
    from gpaw import GPAW, FermiDirac
    start = kw.pop('positions_npz', None)
    host = kw.pop('host', 'unrelaxed')
    atoms, meta = make_structure(nx, nx, **kw)
    if start:
        ref = np.load(start)
        assert len(ref['positions']) == len(atoms)
        atoms.positions = ref['positions']
    t0 = time.time()
    calc = GPAW(mode='lcao', basis='dzp', xc='PBE', h=0.24,
                kpts={'size': (kscf, kscf, 1), 'gamma': True},
                occupations=FermiDirac(0.01), symmetry='off', txt=os.path.join(outdir, name + '.txt'))
    atoms.calc = calc
    atoms.get_potential_energy()
    v = calc.get_electrostatic_potential().mean(axis=(0, 1))
    v_vac = 0.5 * (v[2] + v[-3])
    vbm, cbm = host_edges(host)
    edges = (vbm + v_vac, cbm + v_vac)
    t1 = time.time()
    OMEGA = np.linspace(0.05, 3.0, 119)
    data = bse.collect(calc, OX.kgrid(kopt, kopt), window=win, edges=edges, omega=OMEGA)
    sigma_ip = np.mean([d.pop('sigma_ip') for d in data], axis=0)
    tau = (np.asarray(calc.spos_ac) @ calc.atoms.cell.array)[:, :2]
    out = dict(omega=OMEGA, sigma_ip=sigma_ip, name=name, nx=nx, kscf=kscf, kopt=kopt, meta=meta, data=data,
               orb_atom=bse.orbital_atoms(calc), tau=tau, cell=np.array(calc.atoms.cell),
               edges=edges, v_vac=v_vac, efermi=calc.get_fermi_level(), window=win,
               removed=meta.get('removed', []), t_scf=t1 - t0, t_collect=time.time() - t1)
    pickle.dump(out, open(os.path.join(outdir, name + '.pkl'), 'wb'))
    nstates = [len(d['e']) for d in data]
    print(name, 'k-points', len(data), 'active states per k', min(nstates), max(nstates),
          'transitions', sum(int(d['occ'].sum()) * int((~d['occ']).sum()) for d in data),
          f"scf {t1 - t0:.0f}s collect {time.time() - t1:.0f}s")


if __name__ == '__main__':
    main()

"""Run one structure: SCF, then exact-velocity Kubo optics on a k-mesh.

Usage:
  python exact_optics_run.py NAME NX KSCF KOPT '<json make_structure kwargs>' OUTDIR [--legacy]

NX     supercell size (NX x NX)
KSCF   Monkhorst-Pack size (Gamma-centred) for the self-consistent run
KOPT   Gamma-centred k-mesh on which the optics are evaluated
       non-self-consistently from the converged density
--legacy  also evaluate the conductivity with the previous pipeline
       (real-space blocks rebuilt from the SCF k-mesh), for comparison

Writes OUTDIR/NAME.npz with the in-plane averaged sheet conductivity
(units e^2/4hbar, spin included), the eigenvalues on the optics mesh
(vacuum-aligned), the Fermi level and the structure.
"""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from mos2hamop.structures import make_structure
from mos2hamop import optics_exact as OX

OMEGA = np.linspace(0.05, 3.0, 119)
ETA = 0.08


def main():
    name, nx, kscf, kopt, kw, outdir = sys.argv[1:7]
    legacy = '--legacy' in sys.argv
    nx, kscf, kopt = int(nx), int(kscf), int(kopt)
    kw = json.loads(kw)
    os.makedirs(outdir, exist_ok=True)
    from gpaw import GPAW, FermiDirac
    start = kw.pop('positions_npz', None)
    charge = int(kw.pop('charge', 0))
    spinpol = bool(kw.pop('spinpol', False))
    atoms, meta = make_structure(nx, nx, **kw)
    if start:
        # start from stored positions (e.g. a relaxed structure) of the same cell
        ref = np.load(start)
        assert len(ref['positions']) == len(atoms), 'atom count differs'
        atoms.positions = ref['positions']
        meta['positions_from'] = os.path.basename(start)
    if charge:
        # GPAW handles a charged cell only with full periodicity; the extra charge is
        # then compensated by a uniform background, also across the vacuum
        atoms.pbc = True
        meta['pbc'] = 'all'
    t0 = time.time()
    calc = GPAW(mode='lcao', basis='dzp', xc='PBE', h=0.24,
                kpts={'size': (kscf, kscf, 1), 'gamma': True},
                occupations=FermiDirac(0.01), symmetry='off', charge=charge,
                spinpol=spinpol, txt=os.path.join(outdir, name + '.txt'),
                **(dict(mixer=__import__('gpaw').MixerSum(0.02, 8, 100.0)) if charge else {}))
    if spinpol:
        # start with 1 muB on the three Mo atoms closest to the first vacancy
        ref = make_structure(nx, nx)[0].positions[meta['removed'][0]]
        cinv = np.linalg.inv(atoms.cell.array)
        mo = [i for i in range(len(atoms)) if atoms.numbers[i] == 42]
        dmo = [np.linalg.norm((((atoms.positions[i] - ref) @ cinv + 0.5) % 1 - 0.5) @ atoms.cell.array)
               for i in mo]
        m0 = np.zeros(len(atoms)); m0[np.array(mo)[np.argsort(dmo)[:3]]] = 1.0
        atoms.set_initial_magnetic_moments(m0)
    atoms.calc = calc
    relax = [a for a in sys.argv if a.startswith('--relax')]
    if relax:
        # relax all atoms at fixed cell; --relax=F sets the force limit (eV/A, default 0.05)
        from ase.optimize import BFGS
        fmax = float(relax[0].split('=')[1]) if '=' in relax[0] else 0.05
        BFGS(atoms, logfile=os.path.join(outdir, name + '.relax.log'),
             trajectory=os.path.join(outdir, name + '.traj')).run(fmax=fmax, steps=60)
        out_disp = atoms.positions.copy()
    energy = atoms.get_potential_energy()
    t_scf = time.time() - t0
    ef = calc.get_fermi_level()
    v = calc.get_electrostatic_potential().mean(axis=(0, 1))
    v_vac = 0.5 * (v[2] + v[-3])
    area = float(abs(np.linalg.det(atoms.cell.array[:2, :2])))

    t1 = time.time()
    if spinpol:
        # each spin channel separately (spin factor 1), common Fermi level
        sigs, eigs, eigs_dn = None, None, None
        for s_ in (0, 1):
            ss, ee = OX.sigma_streaming(calc, OX.kgrid(kopt, kopt), area, OMEGA,
                                        mu=ef - v_vac, shift=v_vac, eta=ETA,
                                        thresholds=(None, 1e-3), spin=1.0, spin_index=s_)
            if sigs is None:
                sigs, eigs = ss, ee
            else:
                sigs = {t: sigs[t] + ss[t] for t in sigs}; eigs_dn = ee
    else:
        sigs, eigs = OX.sigma_streaming(calc, OX.kgrid(kopt, kopt), area, OMEGA,
                                        mu=ef - v_vac, shift=v_vac, eta=ETA,
                                        thresholds=(None, 1e-3))
    sig = sigs[None]
    t_opt = time.time() - t1
    out = dict(omega=OMEGA, sigma=sig, sigma_proj=sigs[1e-3], eigs=np.array(eigs),
               efermi=ef - v_vac, v_vac=v_vac, energy=energy, area=area,
               positions=atoms.positions, numbers=atoms.numbers,
               cell=atoms.cell.array, nx=nx, kscf=kscf, kopt=kopt,
               meta=json.dumps({k: (v if not isinstance(v, np.integer) else int(v))
                                for k, v in meta.items() if k != 'removed'}),
               removed=np.array(meta['removed']), t_scf=t_scf, t_opt=t_opt,
               charge=charge, spinpol=spinpol)
    if spinpol:
        out['eigs_dn'] = np.array(eigs_dn)
        out['magmom'] = float(calc.get_magnetic_moment())

    if legacy:
        from gpaw.lcao.tools import get_lcao_hamiltonian
        from mos2hamop.blocks import realspace_matrices, pair_blocks, orbital_offsets
        from mos2hamop.kubo import sigma_xx
        H_skMM, S_kMM = get_lcao_hamiltonian(calc)
        H_kMM = H_skMM[0] - v_vac * S_kMM
        kpts = calc.get_bz_k_points()
        mats = realspace_matrices(H_kMM, S_kMM, kpts, (kscf, kscf))
        mr = {k: (H.real, S.real) for k, (H, S) in mats.items()}
        sam = pair_blocks(mr, atoms.positions, atoms.numbers, atoms.cell.array,
                          (kscf, kscf), rcut=100.0)
        offs, nao = orbital_offsets(atoms.numbers)
        flat = [(offs[s['i']], offs[s['j']], s['H'].shape[0], s['H'].shape[1],
                 s['d'], s['H'], s['S']) for s in sam]
        icell = 2 * np.pi * np.linalg.inv(atoms.cell.array).T
        ks = [kf @ icell for kf in kpts]
        wk = np.ones(len(ks)) / len(ks)
        sl, _, _ = sigma_xx(flat, nao, ks, wk, area, OMEGA, mu=ef - v_vac, eta=ETA)
        out['sigma_legacy'] = sl
    np.savez_compressed(os.path.join(outdir, name + '.npz'), **out)
    print(f'{name}: E={energy:.3f} scf {t_scf:.0f}s optics {t_opt:.0f}s', flush=True)


if __name__ == '__main__':
    main()

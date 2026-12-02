"""Positions of the vacancy levels from the hybrid functional HSE06.

PBE places the occupied vacancy level just above the valence band, while
GW calculations place it inside the valence band. To estimate how a better
treatment of exchange moves the localized vacancy states relative to the
band edges, this script computes HSE06 eigenvalues non-self-consistently on
top of a PBE plane-wave calculation (GPAW) for a stored structure.

Usage: python hse_levels.py STRUCT_NPZ NAME KPTS ECUT OUTDIR [NB_BELOW NB_ABOVE]

STRUCT_NPZ holds positions, numbers and cell (for example
data/exact/arr/single_relaxed.npz). KPTS is the Gamma-centered in-plane
mesh. All eigenvalues are given relative to the vacuum level of the PBE
potential, so the HSE06 corrections of different cells can be compared.
Writes OUTDIR/NAME_hse.json with the PBE and HSE06 eigenvalues of the bands
around the Fermi level at every k-point, the vacuum level, and for every
state the fraction of its (pseudo) density within 1.6 Angstrom of the Mo
atoms that have lost a sulfur neighbor (zero for the pristine layer).
"""
import os, sys, json, time
import numpy as np
from ase import Atoms


def main():
    f, name, kpts, ecut, outdir = sys.argv[1:6]
    nb_lo = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    nb_hi = int(sys.argv[7]) if len(sys.argv) > 7 else 8
    kpts, ecut = int(kpts), float(ecut)
    os.makedirs(outdir, exist_ok=True)
    from gpaw import GPAW, PW, FermiDirac
    from gpaw.hybrids.eigenvalues import non_self_consistent_eigenvalues
    z = np.load(f)
    atoms = Atoms(numbers=z['numbers'], positions=z['positions'], cell=z['cell'], pbc=True)
    nel = sum({42: 14, 16: 6}[int(n)] for n in atoms.numbers)
    nocc = nel // 2
    t0 = time.time()
    calc = GPAW(mode=PW(ecut), xc='PBE', kpts={'size': (kpts, kpts, 1), 'gamma': True},
                occupations=FermiDirac(0.01), symmetry='off', nbands=nocc + nb_hi + 40,
                convergence={'bands': nocc + nb_hi, 'eigenstates': 5e-5}, txt=os.path.join(outdir, name + '_pw.txt'))
    atoms.calc = calc
    atoms.get_potential_energy()
    t_scf = time.time() - t0
    v = calc.get_electrostatic_potential().mean(axis=(0, 1))
    v_vac = float(v.max())          # plateau in the vacuum region
    n1, n2 = nocc - nb_lo, nocc + nb_hi
    # Mo atoms with fewer than six S neighbors (next to a vacancy), with periodic images
    from ase.neighborlist import neighbor_list
    ii, jj = neighbor_list('ij', atoms, 2.7)
    mo = [a for a in range(len(atoms)) if atoms.numbers[a] == 42
          and np.sum((ii == a) & (atoms.numbers[jj] == 16)) < 6]
    gd = calc.wfs.gd
    r = gd.get_grid_point_coordinates() * 0.529177   # Bohr -> Angstrom, shape (3, nx, ny, nz)
    mask = np.zeros(r.shape[1:], bool)
    cell = atoms.cell.array
    for a in mo:
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                c = atoms.positions[a] + i * cell[0] + j * cell[1]
                mask |= np.sum((r - c[:, None, None, None]) ** 2, axis=0) < 1.6 ** 2
    loc = []
    for k in range(len(calc.get_ibz_k_points())):
        row = []
        for n in range(n1, n2):
            psi = calc.get_pseudo_wave_function(band=n, kpt=k, periodic=True)
            w = np.abs(psi) ** 2
            row.append(float(w[mask].sum() / w.sum()) if mo else 0.0)
        loc.append(row)
    ibz = calc.get_ibz_k_points().tolist()
    efermi = float(calc.get_fermi_level())
    gpw = os.path.join(outdir, name + '_pw.gpw')
    calc.write(gpw, mode='all')
    del calc, atoms.calc, r, mask
    import gc
    gc.collect()
    t1 = time.time()
    e_dft, vxc_dft, vxc_hyb = non_self_consistent_eigenvalues(gpw, 'HSE06', n1, n2)
    e_hyb = e_dft - vxc_dft + vxc_hyb
    out = dict(name=name, kpts=kpts, ecut=ecut, nocc=int(nocc), bands=[int(n1), int(n2)],
               ibz_kpts=ibz, v_vac=v_vac, efermi=efermi,
               e_pbe=(e_dft[0] - v_vac).tolist(), e_hse=(e_hyb[0] - v_vac).tolist(),
               loc=loc, mo_near=[int(a) for a in mo],
               t_scf=t_scf, t_hse=time.time() - t1)
    json.dump(out, open(os.path.join(outdir, name + '_hse.json'), 'w'), indent=1)
    os.remove(gpw)
    print(name, 'scf', round(t_scf), 's, hse', round(out['t_hse']), 's')


if __name__ == '__main__':
    main()

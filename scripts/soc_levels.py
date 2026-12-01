"""Size of spin-orbit effects on the band edges and the vacancy levels.

Spin-orbit coupling is added non-self-consistently (gpaw.spinorbit) to
(1) the pristine primitive cell, giving the valence-band splitting at K,
and (2) one sulfur vacancy in a 5x5 cell, giving the splitting of the
in-gap levels at the zone center. Also reports the largest force in the
unrelaxed pristine primitive cell. Writes data/soc_levels.json.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from mos2hamop.structures import make_structure
from gpaw import GPAW, FermiDirac
from gpaw.spinorbit import soc_eigenstates

OUT = os.path.join(os.path.dirname(__file__), '..', 'data', 'soc_levels.json')


def calc_for(atoms, k):
    c = GPAW(mode='lcao', basis='dzp', xc='PBE', h=0.24, kpts={'size': (k, k, 1), 'gamma': True},
             occupations=FermiDirac(0.01), symmetry='off', txt=None)
    atoms.calc = c
    atoms.get_potential_energy()
    return c


def main():
    res = {}
    prim, _ = make_structure(1, 1)
    c = calc_for(prim, 12)
    res['prim_max_force_eV_per_A'] = float(np.abs(prim.get_forces()).max())
    kpts = c.get_ibz_k_points()
    iK = int(np.argmin([np.linalg.norm(k - np.array([1 / 3, 1 / 3, 0])) for k in kpts]))
    res['K_point_scaled'] = kpts[iK].tolist()
    nocc = int(round((14 + 12) / 2))
    soc = soc_eigenstates(c)
    e = soc.eigenvalues()                      # (nk, 2*nbands)
    eK = np.sort(e[iK])
    # with spin-orbit coupling each band holds one electron: the two highest
    # occupied states at K are the spin-split top of the valence band
    res['prim_vb_split_K_meV'] = float((eK[2 * nocc - 1] - eK[2 * nocc - 2]) * 1e3)
    res['prim_cb_split_K_meV'] = float((eK[2 * nocc + 1] - eK[2 * nocc]) * 1e3)
    if len(sys.argv) > 1 and sys.argv[1] == 'prim':
        old = json.load(open(OUT)) if os.path.exists(OUT) else {}
        old.update(res); json.dump(old, open(OUT, 'w'), indent=1); print(json.dumps(old, indent=1))
        return
    # one vacancy, 5x5
    at, _ = make_structure(5, 5, sites=[37])
    c5 = calc_for(at, 2)
    ef = c5.get_fermi_level()
    e0 = np.sort(c5.get_eigenvalues(kpt=0))
    soc5 = soc_eigenstates(c5)
    e1 = np.sort(soc5.eigenvalues()[0])
    # in-gap window from the pristine edges of this cell's own spectrum is not
    # available here; use levels within 1.0 eV around the Fermi level
    gap_lo, gap_hi = ef - 0.75, ef + 0.75
    lev0 = [float(x - ef) for x in e0 if gap_lo < x < gap_hi]
    lev1 = [float(x - ef) for x in e1 if gap_lo < x < gap_hi]
    res['vac_levels_noSOC_minus_Ef'] = lev0
    res['vac_levels_SOC_minus_Ef'] = lev1
    json.dump(res, open(OUT, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

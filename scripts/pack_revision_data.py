"""Pack the results of the revised paper for Zenodo (new version of the
benchmark record): all optics runs (data/exact), the analysis JSON files,
and the LaTeX numbers and tables. The DFT matrices and trained models of
the earlier versions remain in the earlier versions of the record."""
import os, zipfile, glob

ROOT = os.path.join(os.path.dirname(__file__), '..')
D = os.path.join(ROOT, 'data')
OUT = os.path.join(ROOT, 'mos2-vacancy-optics-revision-data.zip')
README = """mos2-vacancy-optics: results of the revised paper
================================================

Paper: "Sub-gap optical absorption of sulfur vacancies in monolayer MoS2:
supercell size effects, vacancy arrangement, and a machine-learning
Hamiltonian model" (T. M. Mahim, M. M. Rahman, A. S. M. Mohsin).
Code: https://github.com/Tanvir-Mahmud-Mahim/mos2-vacancy-optics

Contents
- exact/prim.npz, exact/prist_4x4.npz: pristine MoS2, primitive cell and
  4x4 supercell (validation).
- exact/v1_N3.npz ... v1_N6.npz: one sulfur vacancy in N x N supercells
  (size series).
- exact/arr/*.npz: 5x5 cells with one, two, or three vacancies, random
  displacements, and relaxed structures (single vacancy, nearest-neighbor
  pair, top-and-bottom pair, compact triple).
- exact/check/*.npz: tests of the approximations. Denser optics meshes
  (*_k3, *_k6), relaxed pristine primitive cell (prim_relaxed), copies of
  the relaxed structures, the spin-polarized 4x4 vacancy (v1_N4_spin), and
  the negatively charged, spin-polarized vacancy in a 5x5 cell (single_m1;
  periodic in all three directions with a uniform compensating
  background). Spin-polarized files also hold eigs_dn and magmom.
- exact/legacy/*.npz: five 4x4 structures with both the present optics
  and the optics of the first version (sigma_legacy).
  Each npz holds: omega (eV), sigma (sheet conductivity in e^2/4hbar,
  spin included, xx/yy average), sigma_proj (restricted basis check),
  eigs (eV, vacuum level = 0), efermi, area (A^2), positions, numbers,
  cell, nx, kscf, kopt, meta (JSON), removed (indices of removed S atoms).
- size_convergence.json, arrangement.json, transition_decomp_4x4.json,
  legacy_comparison.json, conv_test.json, ml_gap_validation.json: analysis
  results written by the scripts of the same names.
- checks.json, window_sensitivity.json, eta_spin_checks.json,
  soc_levels.json, vert_levels.json, charged.json: tests of the
  approximations (scripts combine_checks.py, window_sensitivity.py,
  eta_spin_checks.py, soc_levels.py, vert_levels.py, charged_analysis.py).
- decomp_*.json, decomp_pairs_*.json: absorption split by transition class
  for the 5x5 single vacancy and the top-and-bottom pair, without and with
  relaxation (transition_decomp.py, decomp_pairs.py).
- mirror_vert.json, mirror_vert_relaxed.json: mirror symmetry of the
  near-gap states and in-plane optical matrix elements of the
  top-and-bottom pair (mirror_parity.py).
- bse_results.json, bse_spectra.npz: model Bethe-Salpeter calculation
  (screened electron-hole attraction, exchange term from the transition
  densities, vacancy levels corrected with HSE06) for the pristine layer, the
  relaxed single vacancy, the relaxed nearest-neighbor pair and the relaxed
  top-and-bottom pair, for hBN encapsulation and a free-standing layer, with
  the simpler versions of the model under 'variants' (bse_analysis.py).
- hse/*.json, hse_levels.json: PBE and HSE06 eigenvalues of the pristine
  layer and the relaxed vacancy structures, and the resulting corrections of
  the vacancy levels (hse_levels.py, hse_analysis.py).
  bse_checks.json: tests of this model (k-point mesh, width of the atomic
  charges, plane-wave cutoff of the exchange term, limit without attraction;
  bse_checks.py). bse_convergence.json: absorption of the single vacancy for
  seven active spaces (bse_convergence.py). exciton_wannier.json: binding energies of the hydrogen-like
  exciton model and the electron and hole masses (exciton_wannier.py).
- numbers_rev.tex, tab_*.tex: numbers and tables of the paper, written by
  scripts/gen_revision_tables.py.

The optical results of the first version of the paper (earlier versions
of this record: dft_analysis.json, spectral_validation.*) were computed
with an inaccurate velocity operator and are superseded; see the
CHANGELOG of the code repository.
"""


def main():
    files = sorted(glob.glob(os.path.join(D, 'exact', '**', '*.npz'), recursive=True))
    files += [os.path.join(D, f) for f in ['size_convergence.json', 'arrangement.json',
              'transition_decomp_4x4.json', 'legacy_comparison.json', 'conv_test.json',
              'ml_gap_validation.json', 'numbers_rev.tex', 'checks.json', 'window_sensitivity.json',
              'eta_spin_checks.json', 'soc_levels.json', 'vert_levels.json', 'charged.json',
              'mirror_vert.json', 'mirror_vert_relaxed.json', 'bse_results.json',
              'bse_spectra.npz', 'bse_checks.json', 'bse_convergence.json', 'exciton_wannier.json', 'hse_levels.json']]
    files += sorted(glob.glob(os.path.join(D, 'hse', '*.json')))
    files += sorted(glob.glob(os.path.join(D, 'decomp_*.json')))
    files = [f for f in files if os.path.exists(f)]
    files += sorted(glob.glob(os.path.join(D, 'tab_*.tex')))
    with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('README.txt', README)
        for f in files:
            z.write(f, os.path.relpath(f, D))
    print('wrote', OUT, len(files), 'files')


if __name__ == '__main__':
    main()

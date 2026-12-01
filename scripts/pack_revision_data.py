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
  displacements, and one relaxed single vacancy (arrangement series).
- exact/legacy/*.npz: five 4x4 structures with both the present optics
  and the optics of the first version (sigma_legacy).
  Each npz holds: omega (eV), sigma (sheet conductivity in e^2/4hbar,
  spin included, xx/yy average), sigma_proj (restricted basis check),
  eigs (eV, vacuum level = 0), efermi, area (A^2), positions, numbers,
  cell, nx, kscf, kopt, meta (JSON), removed (indices of removed S atoms).
- size_convergence.json, arrangement.json, transition_decomp_4x4.json,
  legacy_comparison.json, conv_test.json, ml_gap_validation.json: analysis
  results written by the scripts of the same names.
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
              'ml_gap_validation.json', 'numbers_rev.tex']]
    files += sorted(glob.glob(os.path.join(D, 'tab_*.tex')))
    with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('README.txt', README)
        for f in files:
            z.write(f, os.path.relpath(f, D))
    print('wrote', OUT, len(files), 'files')


if __name__ == '__main__':
    main()

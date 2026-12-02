# Changelog

All notable changes to this code are listed here, newest first. The
repository has no tags or releases, so entries are dated rather than
numbered.

## Exchange term and HSE06 vacancy levels (December 2026)

- `src/mos2hamop/bse.py`: the exchange term of the Bethe-Salpeter equation,
  either from charges on the atoms (`exchange=True`) or from transition
  densities on the real-space grid (`exchange='grid'`); extra
  quasiparticle shifts of individual states (`shift`); `restrict` keeps the
  original state indices.
- New scripts: `exchange_collect.py` (transition densities rho_t(G) from the
  all-electron wave functions, with the PAW corrections of GPAW),
  `hse_levels.py` (non-self-consistent HSE06 eigenvalues on top of a PBE
  plane-wave calculation) and `hse_analysis.py` (corrections of the vacancy
  levels relative to the band edges).
- `bse_analysis.py`: versions of the model (attraction only, with exchange,
  with PBE or HSE06 levels); the final one has attraction, exchange and
  HSE06 levels. `bse_checks.py`: checks of the final model, including the
  plane-wave cutoff of the exchange term. `fig_bse.py`: new Fig. 4.
- Active space: transitions into and out of the vacancy levels are kept
  from 1.2 eV below the valence band (`bse_analysis.selection`), band-to-band
  transitions within 0.8 eV below and 0.4 eV above the band edges; new
  `bse_convergence.py` tests this choice. `bse.solve_bse` takes `select`
  and `dtype` (single precision for large active spaces) and uses less
  memory; `exchange_collect.py` stores only the selected transitions.
- `fig_ablation.py`, `ml_ablation.py`: plain wording in printed output.

## Electron-hole attraction (December 2026)

- `src/mos2hamop/bse.py` (new): a model Bethe-Salpeter equation built on
  the DFT states. The attraction between electron and hole is the screened
  interaction of a thin layer (Rytova-Keldysh form) between charges on the
  atoms, taken from Lowdin-orthogonalized coefficients. The parameters are
  those measured for MoS2 between hBN layers (Goryca et al. 2019) or
  computed for a free-standing layer (Berkelbach et al. 2013).
- New scripts: `bse_collect.py` (states and optical matrix elements from a
  GPAW run), `bse_analysis.py` (spectra and absorption per vacancy with and
  without the attraction), `bse_checks.py` (k-point mesh, model parameters,
  limit without attraction), `exciton_wannier.py` (hydrogen-like exciton
  model and band masses), `fig_bse.py` (Fig. 4 of the paper).
- `tests/test_wannier_exciton.py` (new): the exciton model reproduces three
  published binding energies.
- `fig_arrangement.py`: markers moved apart so that none overlap.
  `fig_ablation.py`: shorter axis labels.
- `run_pipeline.sh` runs the new steps; `run_first_version.sh` keeps the
  pipeline of the first version.

## Tests of the approximations (December 2026)

- `optics_exact.py`: `lcao_matrices`, `exact_k_data` and `sigma_streaming`
  take `spin_index`, so spin-polarized and charged runs are computed per
  spin channel.
- `exact_optics_run.py`: options `positions_npz`, `charge`, `spinpol` and
  `--relax=FMAX`; spin-polarized runs sum the two spin channels and store
  the magnetic moment.
- `arrangement.py`: relaxed structures are integrated with the band gap of
  the relaxed primitive cell, and their ratios are taken relative to the
  relaxed single vacancy.
- `transition_decomp.py`: states are classified as defect states by their
  weight on the molybdenum atoms next to the vacancies (more than 25%, and
  within 0.15 eV below the valence band to 0.3 eV above the conduction
  band), so that a vacancy level that lies at or just inside a band edge
  is still counted as a defect state; optional stored positions and host
  band edges; all transitions are stored.
- `exact_optics_run.py`: a charged cell is made periodic in all three
  directions (GPAW needs this for a net charge) and uses a slower density
  mixing (`MixerSum(0.02, 8, 100)`).
- New scripts: `window_sensitivity.py`, `soc_levels.py`,
  `eta_spin_checks.py`, `vert_levels.py`, `combine_checks.py`,
  `decomp_pairs.py` (absorption grouped by initial and final state),
  `mirror_parity.py` (mirror symmetry of the states of the top-and-bottom
  vacancy pair and the in-plane optical matrix elements between them), and
  `charged_analysis.py` (negatively charged vacancy).
- `arrangement.py`: in-gap levels are listed up to 0.02 eV below the
  conduction band (was 0.05 eV), so a level just below the band edge is
  included.
- `fig_arrangement.py`: relaxed structures in panels (a) and (b).
  `fig_graphical_abstract.py`: relaxed structures in panel (d).
  `figS_decomp.py`: three panels (single vacancy, top-and-bottom pair
  without and with relaxation).
- `pack_revision_data.py`: packs the new results.

## Revision of the paper (November 2026)

This revision corrects the optical calculation and adds the calculations
asked for in the review.

- **Correction.** `src/mos2hamop/optics_exact.py` (new) computes the
  optical conductivity from Hamiltonian and overlap matrices that GPAW
  evaluates directly at k and k +/- delta, so the k-derivatives need no
  real-space reconstruction. The previous route (`kubo.py` with blocks
  rebuilt by `blocks.realspace_matrices` from the 2 x 2 mesh of a 4 x 4
  cell) mixes atom pairs more than 12.7 A apart with their periodic images,
  while the dzp matrix elements reach about 15 A. It gave wrong velocity
  matrix elements, by factors of tens to hundreds for structures with
  vacancies and displacements. All optical results of the earlier paper
  version came from that route and are superseded.
- `optics_exact.orbital_sites` uses the atom positions as GPAW wraps them
  into the cell (`calc.spos_ac`). Atoms with slightly negative scaled
  coordinates otherwise sit one lattice vector away from GPAW's position
  and add a wrong phase to dH/dk.
- New scripts: `exact_optics_run.py` (one structure: SCF, optional
  relaxation, optics; `--legacy` also runs the old route for comparison),
  `vacancy_sites.py`, `size_convergence.py`, `arrangement.py`,
  `transition_decomp.py`, `legacy_comparison.py`, `ml_gap_validation.py`,
  `gen_revision_tables.py`, and the figure scripts `fig_size.py`,
  `fig_arrangement.py`, `fig_mlgap.py`, `figS_optics_validation.py`,
  `figS_decomp.py`.
- `structures.make_structure` accepts explicit vacancy sites (`sites=`).
- Figure scripts `fig2_ml.py` and `fig_ablation.py`: plain axis labels.
- Scripts and figures of the earlier version that rely on the old optical
  route (`dft_analysis.py`, `analyze_sep.py`, `spectral_validation.py`,
  `hybridization_split.py`, `fig0_abstract.py`, `fig1_concept.py`,
  `fig3_optics.py`, `fig4_coupling.py`, `fig5_spectral.py`,
  `figS_validation.py`, NEGF transport) are kept for the record only and
  are not used by the revised paper.

## Fixes (30 September 2026)

- `scripts/gen_numbers.py`, `scripts/gen_tables.py` and
  `scripts/gen_ablation_table.py` now write their LaTeX files into `data/`
  (`data/numbers.tex`, `data/tab_ml.tex`, `data/tab_configs.tex`,
  `data/tab_ablation.tex`), next to the analysis files they read. Before,
  they wrote into a `paper/` folder that is not in the repository and that
  no script created, so they (and `run_pipeline.sh`, at `gen_numbers.py`)
  stopped with `FileNotFoundError` unless `mkdir -p paper` had been run
  first. File names and contents are unchanged (checked: identical byte for
  byte to the files written by the previous version from the same input).
- `.gitignore`: removed the `paper/` entry; `data/` (already ignored) now
  also holds the LaTeX files, so they are not committed.
- `requirements.txt`: `numpy>=1.24` changed to `numpy>=2.0`, because
  `dft_analysis.py`, `analyze_sep.py` and `spectral_validation.py` call
  `numpy.trapezoid`, which exists only from NumPy 2.0. The other minimums
  were raised to the first releases that work with NumPy 2: `scipy>=1.13`
  (was 1.10), `matplotlib>=3.8.4` (was 3.7), `torch>=2.3` (was 2.0; 2.4.1
  on Windows), `ase>=3.23` (was 3.22) and `gpaw>=25.1` (was 24.1).
  `spglib>=2.0` is unchanged.
- README: removed the `mkdir -p paper` steps and the warnings about the
  missing `paper/` folder, gave the new file locations and minimum
  versions with the reason for each, and recorded what was checked with
  the minimum versions.

## Documentation update (30 September 2026)

Documentation only; no code, data or figure was changed.

- README rewritten as a step-by-step guide: plain-language summary, file
  tree, installation notes (NumPy 2.0 needed in practice, which scripts need
  GPAW or PyTorch, where GPAW looks for its data files), three ways to use
  the code, a table of every script with its outputs, which script makes
  which figure, parameter values as written in the code, what the test
  scripts check, and known caveats.
- Documented that `paper/` must be created before `gen_numbers.py`,
  `gen_tables.py`, `gen_ablation_table.py` or `run_pipeline.sh` is run.
- Added this CHANGELOG and a `CITATION.cff`.

## Initial code (4 September 2026, untagged)

Taken from the git history (18 commits, all on 4 September 2026).

- `src/mos2hamop/`: structure builder, GPAW DFT driver, real-space blocks,
  z-rotations, pair descriptor, distance reference, block networks,
  assembly, exact overlap, Kubo optics, NEGF transmission, device slicing,
  and the canonical-orthogonalization eigensolver.
- `tests/`: real-space transform and rotation check, NEGF chain check, and
  Kubo check on pristine MoS2.
- README, Apache-2.0 license, `requirements.txt`, `run_pipeline.sh`.
- Analysis, training, ablation, table, packaging and figure scripts, and the
  figure PDFs.
- Later the same day: on-site blocks use the full descriptor and pair
  blocks only the distance numbers ("physics-selected descriptor"); a more
  robust eigensolver in the Kubo code; a fixed-seed parity subsample in the
  Zenodo packaging; `range_analysis.py` and a revised `eval_test.py`; one
  correlation value used throughout Figure 3.
- Spectral read-out on 5 x 5 zone-centre cells: `gen_gamma55.py`,
  `spectral_validation.py`, `hybridization_split.py`, `pack_gamma55.py`,
  `fig5_spectral.py`; minimum-image pair enumeration and the projected Kubo
  solve in the library; README updated to the current paper title.
- Figure 4 gained the level-splitting panel; the Figure 5 legend moved
  outside the axes.

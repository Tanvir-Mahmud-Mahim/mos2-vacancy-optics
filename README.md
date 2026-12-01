# Sub-gap optical absorption of sulfur vacancies in monolayer MoS2

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)

Code for the paper **"Sub-gap optical absorption of sulfur vacancies in
monolayer MoS2: supercell size effects, vacancy arrangement, and a
machine-learning Hamiltonian model"** by T. M. Mahim, M. M. Rahman and
A. S. M. Mohsin (BRAC University).

A missing sulfur atom (a sulfur vacancy) adds electron states inside the
band gap of monolayer MoS2, so the layer absorbs light below its band gap.
This code computes that absorption with density functional theory (DFT,
using the open-source code [GPAW](https://gpaw.readthedocs.io)). It
measures how the absorption depends on the size of the simulation cell, on
how vacancies are arranged, on small atomic displacements, on relaxation,
and on the attraction between the excited electron and hole. It also
contains a machine-learning model that predicts the DFT Hamiltonian from
the atomic structure.

> **Correction.** The first version of the paper computed the optical
> response with an inaccurate velocity operator. Its optical results are
> withdrawn and were recomputed with `src/mos2hamop/optics_exact.py`.
> Details are in [CHANGELOG.md](CHANGELOG.md).

## Main results

- One isolated vacancy: the absorption per vacancy, integrated below the
  band gap, is converged within 2% once vacancies are about 16 Å apart
  (5x5 cell). Smaller cells broaden the vacancy levels into bands.
- Vacancy arrangement: distant pairs absorb only 3 to 10% more per vacancy
  than a single vacancy, and close pairs and triples in the same sulfur
  layer absorb up to 24% less, with or without relaxation.
- A pair formed by the top and bottom sulfur atoms of one site absorbs 71%
  more per vacancy without relaxation and 65% less after relaxation. This
  pair keeps the mirror symmetry of the layer, so light only connects
  states of the same symmetry, and relaxation moves the two states of its
  strongest transition into the bands.
- Electron-hole attraction (a model Bethe-Salpeter calculation tuned to
  the measured exciton of MoS2 between hBN layers): it lowers the photon
  energies of the vacancy transitions by about 0.5 eV but changes the
  absorption of a single vacancy by only 15%. It also weakens the effect
  of the arrangement, and for the relaxed top and bottom pair it brings a
  strong transition back below the gap, 0.2 eV below the A exciton.
- Tests of the approximations: denser k-point meshes, broadening,
  integration window, spin polarization, spin-orbit coupling, relaxation,
  and the negatively charged vacancy.

## Install

Python 3.11 or newer.

```
pip install -r requirements.txt
```

GPAW is compiled during installation (a C compiler is needed) and needs its
atomic data files (PAW setups and the `dzp` basis). Set `GPAW_SETUP_PATH`
to the folder that holds them, as described in the
[GPAW installation guide](https://gpaw.readthedocs.io/install.html).

## Reproduce the paper

The results are archived on Zenodo, all versions under
[doi:10.5281/zenodo.22300494](https://doi.org/10.5281/zenodo.22300494) and
the revised paper as version 5
([doi:10.5281/zenodo.24725486](https://doi.org/10.5281/zenodo.24725486)).
Unpack `mos2-vacancy-optics-revision-data.zip` into `data/` to skip the
DFT runs, then rebuild the numbers, tables and figures:

```
python scripts/gen_revision_tables.py
python scripts/fig_size.py          # and the other figure scripts in the table below
```

To recompute everything (hours to days on a few CPU cores):

```
./run_pipeline.sh
```

It runs, in order, the pristine layer and one vacancy in 3x3 to 6x6 cells,
the pairs and triples, the displaced and relaxed structures, the tests of
the approximations, the model Bethe-Salpeter calculation, and the analysis,
tables and figures. Each step skips results that already exist.

### Which script makes what

| Paper item | Script | Input in `data/` |
|---|---|---|
| Fig. 1 (overview) | `fig_graphical_abstract.py` | `size_convergence.json`, `transition_decomp_4x4.json`, `arrangement.json` |
| Fig. 2 and Table 1 (cell size) | `fig_size.py`, `gen_revision_tables.py` | `exact/v1_N*.npz` |
| Fig. 3 and Suppl. Table S2 (arrangement, relaxation) | `fig_arrangement.py`, `gen_revision_tables.py` | `exact/arr/*.npz` |
| Fig. 4 (electron-hole attraction) | `fig_bse.py`, `bse_collect.py`, `bse_analysis.py` | `bse_results.json`, `bse_spectra.npz` |
| Suppl. checks of the attraction model | `bse_checks.py`, `exciton_wannier.py` | `bse_checks.json`, `exciton_wannier.json` |
| Fig. 5 (ML model) | `fig2_ml.py` | `ml_report.json`, `ml_parity.npz` |
| Suppl. check of the optics | `figS_optics_validation.py` | `exact/prim.npz`, `exact/prist_4x4.npz` |
| Suppl. transitions and symmetry | `figS_decomp.py`, `transition_decomp.py`, `mirror_parity.py` | `decomp_*.json`, `mirror_*.json` |
| Suppl. ML comparison and eigenvalues | `fig_ablation.py`, `fig_mlgap.py` | `ablation.json`, `ml_gap_validation.json` |
| Suppl. tests | `combine_checks.py`, `window_sensitivity.py`, `eta_spin_checks.py`, `soc_levels.py`, `charged_analysis.py` | `exact/check/*.npz` |

### The main tools

- `src/mos2hamop/optics_exact.py`: optical conductivity (Kubo-Greenwood
  formula) from the GPAW Hamiltonian and overlap matrices, with velocity
  matrix elements from their exact k-derivatives.
- `src/mos2hamop/bse.py`: a model Bethe-Salpeter equation on top of the DFT
  states, with the screened electron-hole attraction of a thin layer.
- `scripts/exact_optics_run.py NAME NX KSCF KOPT JSON OUTDIR [--relax=FMAX]`
  computes one structure from start to end. `JSON` takes the removed sulfur
  atoms (`"sites"`), random displacements (`"rattle"`, `"seed"`), stored
  positions (`"positions_npz"`), `"charge"` and `"spinpol"`.

## Repository layout

- `src/mos2hamop/`: the Python package (structures, DFT runs, optics,
  Bethe-Salpeter model, machine-learning model, tight-binding tools).
- `scripts/`: runs, analysis, tables and figures.
- `tests/`: quick numerical checks. `python tests/test_wannier_exciton.py`
  runs in seconds and needs no DFT.
- `figures/`: figure PDFs.
- `data/`: results. This folder is not stored on GitHub; the scripts or the
  Zenodo archive fill it.

The machine-learning scripts (`gen_dataset.py`, `build_samples.py`,
`train_models.py`, `ml_validation.py`, `ml_ablation.py`, `gen_gamma55.py`,
`ml_gap_validation.py`) and the scripts of the first version are described
in [DETAILS.md](DETAILS.md). `run_first_version.sh` keeps the pipeline of
the first version for the record; its optical results are superseded.

## Cite

Please cite the paper and the Zenodo record
([doi:10.5281/zenodo.22300494](https://doi.org/10.5281/zenodo.22300494)).
GitHub's "Cite this repository" button reads `CITATION.cff`.

## License and contact

Apache License 2.0 (see `LICENSE`). Questions and bug reports: please open
an issue, or write to Tanvir M. Mahim (tanvir.mahim@bracu.ac.bd).

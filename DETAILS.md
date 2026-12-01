# Detailed notes: machine-learning scripts and the first-version pipeline

This file documents the machine-learning part of the code (data set,
descriptors, training, validation) and the pipeline of the first version
of the paper (`run_first_version.sh`). The optical scripts of the first
version (`dft_analysis.py`, `analyze_sep.py`, `spectral_validation.py`,
`hybridization_split.py` and their figures) used an inaccurate velocity
operator and are kept only for the record. For the revised paper, its
installation and its pipeline, see [README.md](README.md). Section
numbers below refer to the earlier README.

## Contents

- [Extra notes for Sections 1 to 4](#extra-notes-for-sections-1-to-4)
  - [More on Section 1: the steps and the findings in full](#more-on-section-1-the-steps-and-the-findings-in-full)
  - [More on Section 2: the full file tree and the data folder](#more-on-section-2-the-full-file-tree-and-the-data-folder)
  - [More on Section 3: versions, checks, fonts and threads](#more-on-section-3-versions-checks-fonts-and-threads)
  - [More on Section 4: outputs, timings and archive contents](#more-on-section-4-outputs-timings-and-archive-contents)
- [5. The scripts, step by step](#5-the-scripts-step-by-step)
- [6. Which script makes which figure](#6-which-script-makes-which-figure)
- [7. The Python modules](#7-the-python-modules)
- [8. Where the numbers come from](#8-where-the-numbers-come-from)
- [9. Built-in checks](#9-built-in-checks)
- [10. Notes on the calculations](#10-notes-on-the-calculations)
- [11. Version history](#11-version-history)

---

## Extra notes for Sections 1 to 4

### More on Section 1: the steps and the findings in full

The code computes both effects from one quantum-mechanical description of the
electrons. This description is the **Hamiltonian** H, a matrix that gives the
electron energies. The atomic orbitals used here overlap, so H comes together
with an **overlap matrix** S. Here are the steps:

- **Build model sheets with vacancies.** Each model is a repeating patch of the
  crystal (a **supercell**) of 4 x 4 or 5 x 5 unit cells. It has 0 to 3 sulfur
  atoms removed, and its atoms are shaken slightly at random.
- **Compute H and S with density-functional theory (DFT).** DFT is the standard
  first-principles method for electrons in materials. The code runs it with
  the program GPAW, using atom-centered orbitals.
- **Read out two things from the same H and S.** The first is the electronic
  structure (energy levels and mid-gap states). The second is the optical
  conductivity, which tells you how strongly the sheet absorbs light at each
  photon energy. The code computes it with the **Kubo formula**, the standard
  linear-response expression for conductivity. The main optical number is the
  **sub-gap absorption** A_sub: the optical conductivity added up over photon
  energies below the band gap.
- **Learn H and S with machine learning.** Small neural networks predict each
  block of H and S from the positions of nearby atoms. They are compared
  with a conventional two-center tight-binding model (hopping values that depend
  only on the distance between two atoms). For the spectral test, a separate
  set of networks is trained on 16 5 x 5 cells computed at the zone center
  only (a single k-point). Those networks then predict 5 further 5 x 5
  structures that were kept out of their training.

The findings of the first version of the paper about optical brightness
(that the absorption varies by more than two orders of magnitude at a
fixed vacancy count, that isolated vacancies are dark, and that brightness
is a collective property) came from an inaccurate velocity operator and
are withdrawn (see CHANGELOG.md). The revised paper reports, from
`optics_exact.py`:

- One vacancy: the integrated sub-gap absorption per vacancy changes by
  3.9% from 3 x 3 to 6 x 6 cells and is converged within 2% once
  vacancies are 15.9 A apart; most of it comes from transitions between
  the occupied and the empty vacancy levels near 1.0 eV.
- In 5 x 5 cells, pairs 5.5 to 8.4 A apart absorb 3 to 10% more per
  vacancy than a single vacancy, nearest-neighbor pairs and triples 11 to
  24% less, and a top-bottom pair at one site 71% more. Random
  displacements of 0.02 to 0.04 A change the absorption per vacancy by up
  to 26%, and relaxation of a single vacancy lowers it by 18%.
- On the 5 held-out 5 x 5 zone-centre cells, the learned H and S give the
  eigenvalues within 2 eV of mid-gap with a mean absolute deviation of
  73 meV and the band gaps to 86 meV on average.

### More on Section 2: the full file tree and the data folder

```
mos2-vacancy-optics/
|-- README.md            this guide
|-- CHANGELOG.md         what changed, newest first
|-- CITATION.cff         citation details (drives the "Cite this repository" button)
|-- LICENSE              Apache-2.0 license
|-- requirements.txt     Python packages to install
|-- run_pipeline.sh      runs the main steps in order (Linux and macOS; see Section 4)
|-- src/mos2hamop/       the library (the Python package mos2hamop)
|   |-- structures.py    builds the MoS2 supercells with sulfur vacancies (uses ASE)
|   |-- dftrun.py        runs one GPAW DFT calculation and saves H(k), S(k)
|   |-- blocks.py        turns H(k), S(k) into real-space blocks per atom pair
|   |-- rotations.py     rotates orbital blocks about the vertical axis (uses GPAW)
|   |-- features.py      describes each atom pair by its neighbourhood (340 numbers)
|   |-- reference.py     average block versus distance (the starting guess for learning)
|   |-- mlmodel.py       one small neural network per block type (uses PyTorch)
|   |-- assemble.py      predicts and assembles H and S for any structure
|   |-- overlap.py       exact overlap S from GPAW without a full DFT run
|   |-- kubo.py          Kubo optical conductivity from H and S
|   |-- eigsolve.py      stable solver when S is nearly singular
|   |-- negf.py          electron transmission through a device (Green's functions)
|   `-- device.py        cuts a ribbon into slices for negf.py
|-- scripts/             data generation, analysis, tables and figures (Section 5)
|-- tests/               three numerical check scripts (Section 9)
`-- figures/             the eight figure PDFs as committed by the author
```

The scripts write their results to a folder `data/` inside the repository.
This includes the LaTeX number and table files written by `gen_numbers.py`,
`gen_tables.py` and `gen_ablation_table.py` (`data/numbers.tex`,
`data/tab_ml.tex`, `data/tab_configs.tex`, `data/tab_ablation.tex`). They
sit next to the analysis files they are made from. `data/` is not stored on
GitHub (it is listed in `.gitignore`). The scripts that produce the analysis
files create it for you. No script writes outside the repository.

### More on Section 3: versions, checks, fonts and threads

A few things you should know before you install:

- **Why these minimum versions.** `dft_analysis.py`, `analyze_sep.py` and
  `spectral_validation.py` call `numpy.trapezoid`, which first appeared in
  NumPy 2.0. So NumPy 2.0 is the minimum. The other minimums are the first
  releases that work with NumPy 2:
  - SciPy 1.13 and Matplotlib 3.8.4. Older SciPy releases and Matplotlib
    3.7.3 to 3.8.3 declare `numpy<2` or a similar limit. Matplotlib 3.7.0 to
    3.7.2 declare none, but they fail to import with NumPy 2.
  - PyTorch 2.3. Version 2.2.2 failed in my test with "Numpy is not
    available". On Windows, the PyTorch wheels work with NumPy 2 only from
    2.4.1.
  - ASE 3.23. ASE 3.22.1 fails in `ase.build.mx2`, which `structures.py`
    uses, because it calls `numpy.product`, which was removed in NumPy 2.
  - GPAW 25.1. GPAW 24.6.0 requires `numpy<2`. Its release notes say "GPAW
    almost works with numpy-2, but not quite". 25.1.0 is the next release,
    and it drops that limit.
- **Checked with the minimum versions** (30 September 2026, Python 3.11,
  numpy 2.0.0, scipy 1.13.0, matplotlib 3.8.4, torch 2.3.0, ase 3.23.0).
  The three commands of Way A in [README.md](README.md#way-a-check-that-the-lightweight-parts-work-a-few-seconds) ran. They printed
  `max |T-1| in band: 9.07e-06` and `55 train structures, 6 test structures`,
  the same as with current versions, and they wrote `fig1_concept.pdf`.
  `structures.make_structure` built a 4 x 4 cell with two vacancies through
  `ase.build.mx2`. `gen_numbers.py`, `gen_tables.py` and
  `gen_ablation_table.py` ran on made-up test input. I could not check GPAW.
  Building it needs libxc and BLAS, which are not installed on the machine I
  used, so I ran nothing that imports GPAW.
- **Most learning scripts import GPAW even though they run no DFT.** This is
  because `rotations.py` uses GPAW's own rotation matrices. The table below
  shows what each group of scripts needs.

| Scripts | Needs |
|---|---|
| `gen_dataset.py`, `gen_separation.py`, `gen_gamma55.py`, `mos2hamop/overlap.py` | GPAW with its data files, ASE (runs DFT) |
| `build_samples.py`, `train_models.py`, `ml_validation.py`, `ml_ablation.py`, `spectral_validation.py`, `eval_test.py`, `range_analysis.py`, `transport_series.py`, `tests/test_blocks.py` | GPAW (imported only), PyTorch, NumPy; some also ASE |
| `dft_analysis.py`, `analyze_sep.py` | NumPy, SciPy, ASE |
| all `fig*.py`, `gen_numbers.py`, `gen_tables.py`, `gen_ablation_table.py`, `hybridization_split.py`, `pack_*.py`, `manifest.py`, `tests/test_negf_chain.py` | NumPy (and Matplotlib for figures) |

**Fonts (optional).** `scripts/figstyle.py` uses Times New Roman if you put
`times.ttf`, `timesbd.ttf` and `timesi.ttf` in a folder named `fonts/` in
the repository folder (this folder is not on GitHub). Otherwise Matplotlib
prints many `findfont: Font family 'Times New Roman' not found` warnings and
falls back to DejaVu Sans. The figure is still written.

**Threads.** `run_pipeline.sh` sets `OMP_NUM_THREADS=2` unless you have
already set it.

### More on Section 4: outputs, timings and archive contents

**Way A.**

- `test_negf_chain.py` prints the transmission of a perfect one-dimensional
  chain. It should be 1 at every listed energy. When I ran it, it printed
  `max |T-1| in band: 9.07e-06` and took 0.4 s.
- `manifest.py` prints `55 train structures, 6 test structures` and the first
  few entries. When I ran it, it took under 0.1 s.
- `fig1_concept.py` redraws the concept figure. This figure is a drawing and
  needs no data. When I ran it, it took 6 s. **It overwrites
  `figures/fig1_concept.pdf`** and also writes `figures/fig1_concept.png`.

I timed all three on a shared two-core machine.

**Way B.**

For this you need the analysis outputs in `data/`. `scripts/pack_zenodo.py`
writes an archive `mos2-vacancy-optics-benchmark.zip` whose files sit under
`data/`: `dft_analysis.json`, `dft_spectra.npz`, `separation.json`,
`ml_report.json`, `ablation.json`, `models.pkl`, `refs.pkl`,
`ml_parity.npz`, and the `train/` and `sep/` structure files. The structure
files contain the eigenvalues but not H and S. If you unzip that archive
in the repository folder, it fills `data/`. `ml_parity.npz` is a
400,000-point sample drawn with a fixed random seed, not the full set. I
could not check the copy deposited on Zenodo, because its DOI is not
recorded here.

**Way C.**

The DFT steps take most of the time. I did not re-time them for this guide.
`pack_zenodo.py` notes that the raw H(k), S(k) files are about 100 MB per
4 x 4 configuration and about 3 GB in total.

---

## 5. The scripts, step by step

"Not re-timed" means the step needs DFT data or GPAW, which I could not run
for this guide. The repository itself records no run times.

| Command | What it does | Time | Results |
|---|---|---|---|
| `python scripts/gen_dataset.py START END [train\|test]` | Builds entries START to END-1 of the 4 x 4 manifest (`manifest.py`) and runs DFT on each | long (not re-timed) | `data/train/*.npz` or `data/test/*.npz` |
| `python scripts/gen_separation.py [ranks]` | Two top-layer vacancies in a 5 x 5 cell, from touching to far apart (default partner ranks 0, 2, 5, 9, 14), and runs DFT | long (not re-timed) | `data/sep/sep5_*.npz` |
| `python scripts/gen_gamma55.py train\|test I J` | 5 x 5 structures computed at the zone center only (a single k-point) | long (not re-timed) | `data/train55/`, `data/test55/` |
| `python scripts/gen_gamma55.py probe` | One pristine 5 x 5 run, used to measure how long a run takes | long (not re-timed) | `data/probe55/` |
| `python scripts/dft_analysis.py` | For every 4 x 4 training structure: Kubo optical conductivity, sub-gap absorption A_sub, near-zero-frequency conductivity, and number of in-gap states | not re-timed | `data/dft_analysis.json`, `data/dft_spectra.npz` |
| `python scripts/analyze_sep.py` | A_sub versus vacancy separation for the separation series | not re-timed | `data/separation.json` |
| `python scripts/hybridization_split.py` | Width of the band of mid-gap levels versus separation (printed only) | not re-timed | screen |
| `python scripts/build_samples.py train\|test\|train55\|test55` | Cuts H and S into per-atom-pair blocks, rotates them into the pair frame, and computes the pair descriptors | not re-timed | `data/samples_<name>/` |
| `python scripts/train_models.py` | Trains the five block-type networks for H and S on all training structures | not re-timed | `data/models.pkl`, `data/refs.pkl`, `data/train_report.pkl` |
| `python scripts/ml_validation.py` | Retrains on 85% of the structures and measures the error on the other 15% | not re-timed | `data/ml_report.json`, `data/ml_parity.npz` |
| `python scripts/ml_ablation.py` | Five model variants on the same 85/15 split, including the two-center tight-binding baseline | not re-timed | `data/ablation.json` |
| `python scripts/spectral_validation.py` | Trains on the 5 x 5 zone-center set (unless `models55.pkl` exists) and predicts gaps, eigenvalues and A_sub of the 5 held-out structures | not re-timed | `data/models55.pkl`, `data/refs55.pkl`, `data/spectral_validation.json`, `.npz` |
| `python scripts/gen_numbers.py` | Writes key numbers from the analysis files as LaTeX macros | not re-timed | `data/numbers.tex` |
| `python scripts/gen_tables.py` | Writes the held-out error table and the per-configuration table | not re-timed | `data/tab_ml.tex`, `data/tab_configs.tex` |
| `python scripts/gen_ablation_table.py` | Writes the ablation table | not re-timed | `data/tab_ablation.tex` |
| `python scripts/fig*.py` | Draws the figures (Section 6) | fig1: 6 s; others not re-timed | `figures/` |
| `python scripts/eval_test.py` | Optional: errors of the trained 4 x 4 models on the 6 test structures | not re-timed | `data/eval_test.json`, `data/eval_parity.npz`, `data/eval_eigs.npz` |
| `python scripts/range_analysis.py` | Optional: shows why the 4 x 4 cells with the 2 x 2 k-point grid cannot be read out spectrally by an 11 A local model (printed only) | not re-timed | screen |
| `python scripts/transport_series.py` | Optional: transmission through a ribbon (24 x 4 cells) versus vacancy count, built from the learned model | not re-timed | `data/transport.json` |
| `python scripts/pack_zenodo.py` | Packs the 4 x 4 benchmark without the raw H, S | not re-timed | `mos2-vacancy-optics-benchmark.zip` |
| `python scripts/pack_gamma55.py` | Packs the 5 x 5 spectral benchmark | not re-timed | `data/gamma55-spectral-benchmark.zip` |
| `python scripts/manifest.py` | Prints the size of the 4 x 4 training and test manifests | under 0.1 s | screen |

`build_samples.py test55` appears in the earlier README, but no script reads
its output (`data/samples_test55/`). `spectral_validation.py` reads the raw
`data/test55/` files directly. `eval_test.py`, `range_analysis.py` and
`transport_series.py` are not called by `run_pipeline.sh`, and no figure
uses their output.

All random choices use fixed seeds written in the scripts. This covers which
S atoms are removed, how atoms are shaken, the train/test split, and network
initialization.

---

## 6. Which script makes which figure

The figure labels come from each script's own description. The PDFs
committed in `figures/` are my versions.

| File | Label in the script | Content | Data needed | Drawn by |
|---|---|---|---|---|
| `fig0_abstract.pdf` | Graphical abstract | Vacancy structure and sub-gap spectra | `dft_spectra.npz` | `fig0_abstract.py` |
| `fig1_concept.pdf` | Figure 1 | Concept: structure, one Hamiltonian, two read-outs (drawn, not computed) | none | `fig1_concept.py` |
| `fig2_ml.pdf` | Figure 2 | Learned versus DFT matrix elements; error versus distance; error per block type | `ml_parity.npz`, `ml_report.json` | `fig2_ml.py` |
| `fig3_optics.pdf` | Figure 3 | Spectra by vacancy count; A_sub versus density; A_sub versus in-gap states | `dft_spectra.npz`, `dft_analysis.json` | `fig3_optics.py` |
| `fig4_coupling.pdf` | Figure 4 | In-gap states and near-zero-frequency conductivity versus density; isolated pair is dark; level splitting versus separation | `dft_analysis.json`, `separation.json`, `data/sep/*.npz` | `fig4_coupling.py` |
| `fig5_spectral.pdf` | Figure 5 | Learned versus DFT spectra, A_sub and gaps on the 5 x 5 test cells | `spectral_validation.json`, `.npz` | `fig5_spectral.py` |
| `figS_validation.pdf` | Supplementary validation figure | Pristine absorption edge; transmission of a one-dimensional chain | `dft_spectra.npz` | `figS_validation.py` |
| `fig_ablation.pdf` | (no number given) | Ablation and comparison with two-center tight binding | `ablation.json` | `fig_ablation.py` |

Every figure script also writes a `.png`, except `fig5_spectral.py`, which
writes only the PDF.

---

## 7. The Python modules

| File | What it contains |
|---|---|
| `structures.py` | `supercell`, `sulfur_indices`, `make_structure`: MoS2 supercells from ASE's `mx2` builder; vacancies and random shaking with fixed seeds |
| `dftrun.py` | `run_structure`: GPAW calculation, energies shifted so the vacuum level is zero, and saving of H(k), S(k), eigenvalues, forces and geometry |
| `blocks.py` | Orbital counts (Mo 29, S 13); inverse Fourier transform H(k) to H(R); cutting per-pair blocks at the nearest periodic copy |
| `rotations.py` | Rotation of orbital blocks about the vertical axis, using GPAW's `gpaw.rotation` |
| `features.py` | Pair descriptor: 4 distance numbers plus a smoothed neighbor cloud around each end of the pair, in the pair's own frame (340 numbers in total) |
| `reference.py` | `DistanceReference`: mean block per distance bin (one bin for on-site blocks); the networks learn only the difference from it |
| `mlmodel.py` | Five block types; `BlockMLP` (two hidden layers of 320 units, SiLU activation); `BlockModel` training with Adam and early stopping; on-site blocks use the full descriptor, pair blocks only the 4 distance numbers |
| `assemble.py` | Lists pairs within 11 A, predicts blocks, rotates them back, and averages each block with its reverse so H and S stay symmetric |
| `overlap.py` | Exact S from a single non-converged GPAW step (S does not depend on the self-consistent density) |
| `kubo.py` | `bloch_matrices`, `sigma_xx`: Kubo-Greenwood conductivity with Gaussian broadening, in units of e^2/(4 hbar) |
| `eigsolve.py` | `gen_eigh`: solves H c = E S c after dropping directions where S has eigenvalues below a threshold (canonical orthogonalization) |
| `negf.py` | Surface Green's function of a semi-infinite lead (Sancho-Rubio method) and transmission through a chain of slices (recursive Green's function) |
| `device.py` | `build_layers`: splits a ribbon into principal layers (slices) and collects the couplings between neighboring slices |

---

## 8. Where the numbers come from

All values below are as written in the code. The code gives no literature
source for them. The comments label the lattice values "PBE".

**Structure** (`structures.py`, `atomrender.py`):

| Quantity | Value |
|---|---|
| In-plane lattice constant | 3.184 A ("PBE in-plane lattice constant") |
| Vertical S-S distance | 3.127 A ("PBE S-S vertical distance") |
| Vacuum on each side of the sheet | 5.5 A (see Section 10) |
| 4 x 4 supercell | 16 Mo + 32 S = 48 atoms before vacancies (I checked this) |
| 5 x 5 supercell | 75 atoms before vacancies (I checked this) |
| Random shaking ("rattle") | Gaussian, standard deviation 0 to 0.06 A, set per structure in the manifests |
| Strain (4 x 4 set) | -1% or +1% (test: +0.8%) |

**DFT settings** (`dftrun.py`): GPAW, atom-centered orbitals (`mode='lcao'`)
with the `dzp` basis, PBE exchange-correlation, grid spacing 0.24 A,
Fermi-Dirac smearing 0.01 eV, symmetry off. The k-point grid is centered on
the zone center. It is 2 x 2 x 1 by default (4 x 4 set and separation
series) and 1 x 1 x 1 for the 5 x 5 zone-center set.

**Datasets** (`manifest.py`, `gen_gamma55.py`, `gen_separation.py`):

| Set | Cell | Structures | Content |
|---|---|---|---|
| `train` | 4 x 4 | 55 | 11 pristine, 16 with 1 vacancy (4 in the bottom layer), 14 with 2, 6 with 3, 8 strained (4 pristine, 4 with 1 vacancy) |
| `test` | 4 x 4 | 6 | 1 pristine, 1 with 1 vacancy, 2 with 2, 1 with 3, 1 strained with 1 vacancy |
| `train55` | 5 x 5, zone center | 16 | 4 pristine, 5 with 1 vacancy, 4 with 2, 3 with 3 |
| `test55` | 5 x 5, zone center | 5 | 1 pristine, 1 with 1 vacancy, 2 with 2, 1 with 3 |
| `sep` | 5 x 5 | 5 | 2 top-layer vacancies at partner ranks 0, 2, 5, 9, 14; shaken by 0.02 A (seed 7) |

I checked the counts of 55, 6, 16 and 5 by running the manifest code.

**Optics and electronic structure** (`dft_analysis.py`, `analyze_sep.py`,
`spectral_validation.py`):

| Quantity | Value |
|---|---|
| Photon energies | 0.05 to 3.0 eV, 90 points |
| Broadening | 0.08 eV (Gaussian) |
| Electron temperature in the Kubo formula | 300 K (default of `sigma_xx`) |
| A_sub window | 0.15 eV to (pristine gap - 0.2 eV) |
| Near-zero-frequency conductivity | value at the grid point closest to 0.1 eV |
| In-gap states | eigenvalues between (pristine valence top + 0.1 eV) and (pristine conduction bottom - 0.1 eV), per k-point |
| Vacancy density | vacancies / 32 S sites x 100% (4 x 4 cells) |
| Electron count | 14 per Mo and 6 per S (valence electrons) |

**Learned Hamiltonian** (`features.py`, `mlmodel.py`, `train_models.py`,
`ml_validation.py`, `ml_ablation.py`, `spectral_validation.py`):

| Quantity | Value |
|---|---|
| Pair range | 11 A |
| Neighbor radius in the descriptor | 6 A, 6 radial Gaussians (width 0.9 A), angular order 3 |
| Descriptor length | 340 (I checked this) |
| Distance-reference bins | 24 |
| Network | 2 hidden layers of 320 units, SiLU; Adam, learning rate 1e-3, batch 512, 10% of blocks held back for early stopping |
| Epochs (maximum) | H: 350, S: 250 (`train_models.py`, `spectral_validation.py`); 300 (`ml_validation.py`); 220 (`ml_ablation.py`) |
| Held-out split | 85% / 15% by structure, random seed 0 |
| Overlap threshold | 1e-4 by default; 0.1 for the learned-versus-DFT comparison in `spectral_validation.py` |

---

## 9. Built-in checks

The three scripts in `tests/` print numbers for you to read. None of them
stops with an error when a value is off, so there is no automatic pass/fail.

- **`tests/test_negf_chain.py`** (no data needed). It computes the
  transmission of a clean one-dimensional chain, which should be exactly 1
  inside the band. When I ran it, the largest deviation was 9.07e-06. It also
  prints the transmission of a two-channel chain with one raised slice. That
  value is 1.4706 at zero energy, where 2 would be the value without the
  barrier.
- **`tests/test_blocks.py`** (needs `data/train/prist_000.npz` and GPAW). It
  checks that H(R) transforms back to the stored H(k), that H(R) is real,
  and that H is symmetric between pairs (i, j) and (j, i). It also checks
  that equivalent Mo-S and Mo-Mo pairs give the same block once rotated into
  their own frame.
- **`tests/test_kubo_pristine.py`** (needs `data/kubo_prim.npz`). It computes
  the optical conductivity of the perfect crystal on a dense 18 x 18 k-point
  grid. It prints the smallest direct gap and the conductivity below and
  above the edge. No script in this repository creates `data/kubo_prim.npz`.
  The test opens the file by a relative path, so run it from the repository
  folder.

Other checks inside the scripts:

- `build_samples.py` prints and saves the largest imaginary part of H(R).
  It should be close to zero because the orbitals are real.
- `transport_series.py` prints `maxskip`, the largest slice-to-slice jump with
  a nonzero coupling. The method assumes that only neighboring slices
  couple, so `maxskip` should be 1.
- `spectral_validation.py` records the gap and A_sub three ways: the exact
  DFT result, DFT in the reduced subspace, and the learned model. This lets
  you see the effect of the subspace reduction itself.
- `range_analysis.py` shows how the eigenvalues change when the exact DFT
  blocks are cut off at 11 A.

---

## 10. Notes on the calculations

- **Units.** Energies are in eV, lengths in angstrom (A), k in 1/A. The
  optical conductivity is per MoS2 layer, in units of e^2/(4 hbar). A_sub is
  the conductivity integrated over photon energy (trapezoid rule), so its unit
  is eV x e^2/(4 hbar).
- **Energy reference.** `dftrun.py` shifts every H so that the vacuum level
  is zero. It takes the vacuum level from the plane-averaged electrostatic
  potential near the cell edge. As a result, all structures share one energy
  zero.
- **Chemical potential.** `dft_analysis.py` and `analyze_sep.py` use the DFT
  Fermi level. `spectral_validation.py` places it in the middle of the gap,
  using the electron count. It does this the same way for DFT and for the
  learned model.
- **Optics approximation.** The velocity operator uses only the distances
  between atoms. Dipoles within a single atom are neglected, as the
  `kubo.py` description states. Only the x-direction conductivity
  (sigma_xx) is computed.
- **Real-space blocks.** A calculation on a 2 x 2 k-point grid defines H(R) on
  a torus two supercells wide. Each pair is taken at its nearest periodic
  copy. With 4 x 4 cells, the largest such pair distance is 14.79 A. With
  5 x 5 cells at the zone center only, it is 9.32 A, inside the 11 A learning
  range. I checked both values, and they match the scripts' own statements
  (14.8 A and about 9.3 A).
- **Nearly singular overlap.** The `dzp` basis gives an overlap matrix with
  eigenvalues close to zero. Small errors along those directions get
  amplified, so `eigsolve.py` drops them. `spectral_validation.py` uses a
  larger threshold (0.1) for both DFT and the learned model. That way, both
  are compared in the same subspace.
- **Proposed model.** On-site blocks use the full neighborhood descriptor.
  Pair blocks use only the 4 distance numbers. In `ml_ablation.py` these are
  variants E and D. The "proposed" rows of `fig_ablation.py` and
  `gen_ablation_table.py` combine E for on-site blocks with D for pair
  blocks.
- **Vacuum value.** The code uses 5.5 A of vacuum on each side. I checked
  this: the 4 x 4 cell is 14.13 A tall. The text descriptions in
  `structures.py` and `dftrun.py` say 7.5 A, which does not match the code.
- **Values fixed inside `gen_numbers.py`.** `subgapPeak` is always written
  as 1.3. If `ml_report.json` or `ablation.json` is missing, the script
  writes built-in fallback numbers instead of stopping. Make sure both files
  exist before you trust `data/numbers.tex`.
- **License file.** `LICENSE` is the standard Apache 2.0 text. The
  copyright line in its appendix (line 190) is still the template
  `Copyright [yyyy] [name of copyright owner]`. So the file names no
  copyright holder or year.
- **Titles in older files.** `run_pipeline.sh` and the text written by
  `pack_zenodo.py` still carry earlier working titles of the paper. The
  title at the top of this guide is the one in the latest README commit and
  in `pack_gamma55.py`.

---

## 11. Version history

The repository has no tags or version numbers. All code, tests and figures
were committed on 4 September 2026 (18 commits). Two more changes followed,
both on 30 September 2026: a documentation update and a set of fixes. The
fixes write the LaTeX files to `data/` instead of `paper/` and correct the
minimum versions in `requirements.txt`. The revision of the paper
(November and December 2026), which corrects the optical calculation and
adds the size, arrangement, relaxation, and other tests, is also described
in [CHANGELOG.md](CHANGELOG.md). The scripts of the revised paper are
listed in the README, under "Revised paper"; the table in Section 5 covers
the scripts of the first version.

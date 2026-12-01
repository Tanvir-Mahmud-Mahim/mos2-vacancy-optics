"""Held-out test of the machine-learning Hamiltonian model on 5x5 cells.

For each held-out zone-center-sampled 5x5 structure (data/test55, written by
gen_gamma55.py), the fully predicted H and S are assembled from the geometry
alone with the trained block models (data/models55.pkl, refs55.pkl) and
diagonalized at the zone center. At the zone center the sum of the folded
real-space blocks is the exact Hamiltonian, so the eigenvalues are an exact
test of the model (no velocity operator is involved).

Compared quantities:
  gap_exact  DFT gap from the full generalized eigenproblem
  gap_dft    DFT gap in the well-conditioned overlap subspace (s > THRESH)
  gap_ml     model gap in the same subspace
  eig_mae    mean absolute difference of model and DFT eigenvalues (same
             subspace) within 2 eV of mid-gap, after aligning mid-gaps
Writes data/ml_gap_validation.json.
"""
import os, sys, glob, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from spectral_validation import load_models, flat_from_dft, flat_from_ml, ROOT
from mos2hamop.kubo import bloch_matrices
from mos2hamop.eigsolve import gen_eigh

THRESH = 0.1


def gamma_eigs(flat, nao, thresh):
    H, S, _, _ = bloch_matrices(flat, nao, np.zeros(3), None)
    if thresh is None:
        from scipy.linalg import eigh
        return eigh(0.5 * (H + H.conj().T), 0.5 * (S + S.conj().T), eigvals_only=True)
    return gen_eigh(H, S, thresh=thresh, eigvals_only=True)


def main():
    models, refs = load_models()
    out = []
    for fn in sorted(glob.glob(os.path.join(ROOT, 'test55', '*.npz'))):
        d = np.load(fn)
        name = os.path.basename(fn)[:-4]
        num = d['numbers']
        nocc = int(round((14 * (num == 42).sum() + 6 * (num == 16).sum()) / 2))
        nvac = int(50 - (num == 16).sum())
        fd, nao = flat_from_dft(d)
        fm, _ = flat_from_ml(d, models, refs)
        we = gamma_eigs(fd, nao, None)
        wd = gamma_eigs(fd, nao, THRESH)
        wm = gamma_eigs(fm, nao, THRESH)
        g = lambda w: float(w[nocc] - w[nocc - 1])
        mid = lambda w: 0.5 * (w[nocc] + w[nocc - 1])
        n = min(len(wd), len(wm))
        a, b = wd[:n] - mid(wd), wm[:n] - mid(wm)
        win = np.abs(a) < 2.0
        stored = d['eigenvalues'][0]
        r = dict(name=name, nvac=nvac, gap_exact=g(we), gap_dft=g(wd), gap_ml=g(wm),
                 eig_mae_meV=float(np.abs(a - b)[win].mean() * 1e3),
                 exact_vs_stored_meV=float(np.abs(we[:len(stored)] - stored).max() * 1e3),
                 eig_dft=a[win].tolist(), eig_ml=b[win].tolist())
        out.append(r)
        print(f"{name}: nv={nvac} gap exact {r['gap_exact']:.3f} proj {r['gap_dft']:.3f} "
              f"ML {r['gap_ml']:.3f} | eig MAE {r['eig_mae_meV']:.0f} meV | "
              f"check vs stored {r['exact_vs_stored_meV']:.1f} meV", flush=True)
    gx = np.array([r['gap_dft'] for r in out]); gm = np.array([r['gap_ml'] for r in out])
    summ = dict(thresh=THRESH, gap_mae_meV=float(np.abs(gm - gx).mean() * 1e3),
                gap_max_meV=float(np.abs(gm - gx).max() * 1e3),
                eig_mae_meV=float(np.mean([r['eig_mae_meV'] for r in out])),
                proj_shift_max_meV=float(max(abs(r['gap_exact'] - r['gap_dft']) for r in out) * 1e3))
    json.dump(dict(summary=summ, results=out),
              open(os.path.join(ROOT, 'ml_gap_validation.json'), 'w'), indent=1)
    print(summ)


if __name__ == '__main__':
    main()

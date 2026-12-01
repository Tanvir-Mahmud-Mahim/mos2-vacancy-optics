"""Figure: zone-center eigenvalues of five unseen 5x5 structures,
ML model against DFT (data/ml_gap_validation.json)."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import figstyle as F
import matplotlib.pyplot as plt

D = os.path.join(os.path.dirname(__file__), '..', 'data')


def main():
    v = json.load(open(os.path.join(D, 'ml_gap_validation.json')))
    res = v['results']
    fig, ax = plt.subplots(1, 2, figsize=(6.0, 2.7))
    a = ax[0]
    gd = np.array([r['gap_dft'] for r in res]); gm = np.array([r['gap_ml'] for r in res])
    lo, hi = 0, 1.15 * max(gd.max(), gm.max())
    a.plot([lo, hi], [lo, hi], '--', color='0.6', lw=0.8)
    cols = [F.SEQ[0], F.SEQ[2], F.SEQ[4], F.SEQ[5], F.SEQ[6]]
    for i, r in enumerate(res):
        a.plot(r['gap_dft'], r['gap_ml'], 'o', ms=5, mfc='white', color=cols[i % 5],
               label=f"T{i + 1} ({r['nvac']} vac.)")
    a.set_xlim(lo, hi); a.set_ylim(lo, hi); a.set_aspect('equal')
    a.set_xlabel('DFT gap (eV)'); a.set_ylabel('ML gap (eV)')
    a.legend(fontsize=6.6, loc='upper left', handlelength=1.0)
    F.panel_label(a, '(a)')
    b = ax[1]
    b.plot([-2, 2], [-2, 2], '--', color='0.6', lw=0.8)
    for i, r in enumerate(res):
        b.plot(r['eig_dft'], r['eig_ml'], '.', ms=2.5, color=cols[i % 5])
    b.set_xlim(-2, 2); b.set_ylim(-2, 2); b.set_aspect('equal')
    b.set_xlabel('DFT eigenvalue $-$ mid-gap (eV)'); b.set_ylabel('ML eigenvalue $-$ mid-gap (eV)')
    F.panel_label(b, '(b)')
    fig.tight_layout(w_pad=1.5)
    out = os.path.join(os.path.dirname(__file__), '..', 'figures', 'fig_mlgap.pdf')
    fig.savefig(out); print('wrote', out)


if __name__ == '__main__':
    main()

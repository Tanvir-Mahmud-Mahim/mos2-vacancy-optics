"""Figure: supercell-size convergence of an isolated sulfur vacancy.

(a) Sub-gap conductivity per vacancy, sigma * A_cell / n_vac, for NxN cells.
(b) Width of the in-gap defect bands versus vacancy-vacancy distance L.
(c) Integrated sub-gap absorption per vacancy, kappa, versus L.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import figstyle as F
import matplotlib.pyplot as plt

RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'data', 'exact')
ROOT = os.path.join(os.path.dirname(__file__), '..', 'data')


def main():
    sc = json.load(open(os.path.join(ROOT, 'size_convergence.json')))
    rows = sc['rows']; gap = sc['gap']
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.45))
    a = ax[0]
    a.axvspan(0.15, gap - 0.2, color='0.92', lw=0, zorder=0)
    ymax = 0.0
    for i, r in enumerate(rows):
        d = np.load(os.path.join(RUN, f"v1_N{r['N']}.npz"))
        y = d['sigma'] * d['area']
        m = d['omega'] < gap - 0.2
        ymax = max(ymax, y[m].max())
        a.plot(d['omega'], y, lw=1.1,
               color=F.SEQ[min(2 * i, len(F.SEQ) - 1)], label=f"{r['N']}$\\times${r['N']}")
    a.set_xlim(0.05, gap - 0.1)
    a.text(0.97, 0.06, 'window of $A_{\\mathrm{sub}}$', transform=a.transAxes, ha='right', fontsize=6.6, color='0.35')
    a.set_ylim(0, 1.6 * ymax)
    a.set_xlabel('photon energy (eV)')
    a.set_ylabel(r'$\sigma A_{\mathrm{cell}}$ per vacancy ($\sigma_0$ Å$^2$)')
    a.legend(fontsize=6.6, loc='upper left', ncol=2, handlelength=1.2,
             columnspacing=0.8)
    F.panel_label(a, '(a)')

    b = ax[1]
    L = [r['L'] for r in rows]
    nlev = max(len(r['levels']) for r in rows)
    marks = ['o', 's', 'D']
    for j in range(nlev):
        xs, ys = [], []
        for r in rows:
            if j < len(r['levels']):
                xs.append(r['L']); ys.append(r['levels'][j]['width'] * 1e3)
        b.plot(xs, ys, marks[j % 3] + '-', ms=4, lw=1.0, mfc='white',
               color=F.SEQ[2 * j], label=['occupied level', 'empty level 1', 'empty level 2'][j])
    b.set_yscale('log')
    b.set_xlabel('vacancy separation $L$ (Å)')
    b.set_ylabel('defect band width (meV)')
    b.legend(fontsize=6.6, loc='upper right', handlelength=1.2)
    F.panel_label(b, '(b)')

    c = ax[2]
    k = np.array([r['kappa'] for r in rows])
    c.plot(L, k, 'o-', color=F.C['navy'], ms=4.5, mfc='white', lw=1.1)
    ref = k[-1]
    c.axhspan(ref * 0.95, ref * 1.05, color='0.9', lw=0, zorder=0)
    c.set_xlabel('vacancy separation $L$ (Å)')
    c.set_ylabel(r'$\kappa$ ($\sigma_0$ eV Å$^2$)')
    c.set_ylim(0, 1.25 * max(k))
    F.panel_label(c, '(c)')
    fig.tight_layout(w_pad=1.0)
    out = os.path.join(os.path.dirname(__file__), '..', 'figures', 'fig_size.pdf')
    fig.savefig(out)
    print('wrote', out)


if __name__ == '__main__':
    main()

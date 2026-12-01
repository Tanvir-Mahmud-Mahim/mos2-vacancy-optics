"""Graphical abstract: size-converged sub-gap absorption of one vacancy
and the effect of vacancy arrangement (data/exact, data/arrangement.json)."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import figstyle as F
import matplotlib.pyplot as plt

D = os.path.join(os.path.dirname(__file__), '..', 'data')


def main():
    sc = json.load(open(os.path.join(D, 'size_convergence.json')))
    ar = json.load(open(os.path.join(D, 'arrangement.json')))
    gap = sc['gap']
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.8))
    a = ax[0]
    a.axvspan(0.15, gap - 0.2, color='0.93', lw=0, zorder=0)
    for N, c, ls in [(3, F.C['orange'], '--'), (6, F.C['navy'], '-')]:
        d = np.load(os.path.join(D, 'exact', f'v1_N{N}.npz'))
        a.plot(d['omega'], d['sigma'] * d['area'], ls, color=c, lw=1.5,
               label=f'{N}$\\times${N} supercell')
    a.set_xlim(0.4, gap - 0.1); a.set_ylim(0, 150)
    a.set_xlabel('photon energy (eV)'); a.set_ylabel('absorption per vacancy\n' + r'($\sigma A_{\mathrm{cell}}$, $\sigma_0$ Å$^2$)')
    a.legend(loc='upper left', fontsize=8)
    a.set_title('one S vacancy in monolayer MoS$_2$', fontsize=9)
    b = ax[1]
    R = ar['rows']
    keys = [('tri_compact', 'triple,\ncompact'), ('pair_s1', 'pair,\n3.2 Å'), ('single', 'single'),
            ('pair_s2', 'pair,\n5.5 Å'), ('pair_s4', 'pair,\n8.4 Å'), ('pair_vert', 'pair,\ntop-bottom')]
    v = [R[k]['ratio'] for k, _ in keys]
    cols = [F.C['red'] if x < 0.97 else (F.C['green'] if x > 1.3 else F.C['teal']) for x in v]
    cols[2] = F.C['gray']
    b.bar(range(len(v)), v, color=cols, width=0.65)
    for i, x in enumerate(v):
        b.text(i, x + 0.04, f'{x:.2f}', ha='center', fontsize=8)
    b.axhline(1, color='0.4', lw=0.8, ls='--')
    b.set_xticks(range(len(v))); b.set_xticklabels([l for _, l in keys], fontsize=7.5)
    b.set_ylim(0, 2.0); b.set_ylabel('absorption per vacancy\nrelative to single')
    b.set_title('vacancy arrangement (5$\\times$5 cells)', fontsize=9)
    fig.tight_layout(w_pad=2.0)
    out = os.path.join(os.path.dirname(__file__), '..', 'figures', 'graphical_abstract.pdf')
    fig.savefig(out); fig.savefig(out.replace('.pdf', '.png'), dpi=300); print('wrote', out)


if __name__ == '__main__':
    main()

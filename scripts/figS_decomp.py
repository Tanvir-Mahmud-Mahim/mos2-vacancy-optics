"""Supplementary figure: sub-gap conductivity of one vacancy in a 4x4 cell
split by transition class (data/transition_decomp_4x4.json)."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import figstyle as F
import matplotlib.pyplot as plt

D = os.path.join(os.path.dirname(__file__), '..', 'data')


def main():
    t = json.load(open(os.path.join(D, 'transition_decomp_4x4.json')))
    gap = json.load(open(os.path.join(D, 'size_convergence.json')))['gap']
    o = np.array(t['omega']); s = {k: np.array(v) for k, v in t['spectra'].items()}
    lab = {'DD': 'occupied defect level to empty defect levels',
           'VD': 'valence band to empty defect levels',
           'DC': 'occupied defect level to conduction band',
           'VC': 'valence band to conduction band'}
    col = {'DD': F.C['navy'], 'VD': F.C['orange'], 'DC': F.C['green'], 'VC': F.C['gray']}
    fig, a = plt.subplots(figsize=(3.6, 3.0))
    a.axvspan(0.15, gap - 0.2, color='0.93', lw=0, zorder=0)
    tot = sum(s.values())
    a.plot(o, tot, color='k', lw=1.3, label='total')
    for k in ['DD', 'VD', 'DC', 'VC']:
        if k in s:
            a.plot(o, s[k], lw=1.4, ls='--' if k in ('DC', 'VC') else '-', color=col[k], label=lab[k])
    a.set_xlim(0.5, 1.9); a.set_ylim(0, 1.6)
    a.set_xlabel('photon energy (eV)'); a.set_ylabel(r'$\sigma/\sigma_0$')
    a.legend(fontsize=6.8, loc='lower left', bbox_to_anchor=(0, 1.02), ncol=1, handlelength=2.2)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), '..', 'figures', 'figS_decomp.pdf')
    fig.savefig(out); print('wrote', out)


if __name__ == '__main__':
    main()

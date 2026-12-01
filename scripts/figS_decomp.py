"""Supplementary figure: sub-gap conductivity split by transition class.

(a) one vacancy in a 4x4 cell (data/transition_decomp_4x4.json);
(b) the top-and-bottom vacancy pair in a 5x5 cell, unrelaxed
    (data/decomp_vert.json); (c) the same pair relaxed
    (data/decomp_vert_relaxed.json). Panels (b) and (c) are drawn only when
    their files exist. The shaded range is the integration window.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import figstyle as F
import matplotlib.pyplot as plt

D = os.path.join(os.path.dirname(__file__), '..', 'data')
LAB = {'DD': 'defect to defect', 'VD': 'valence band to defect',
       'DC': 'defect to conduction band', 'VC': 'valence band to conduction band'}
COL = {'DD': F.C['navy'], 'VD': F.C['orange'], 'DC': F.C['green'], 'VC': F.C['gray']}


def panel(a, t, gap, title, per_vacancy=1.0):
    o = np.array(t['omega']); s = {k: np.array(v) / per_vacancy for k, v in t['spectra'].items()}
    a.axvspan(0.15, gap - 0.2, color='0.93', lw=0, zorder=0)
    tot = sum(s.values())
    a.plot(o, tot, color='k', lw=1.3, label='total')
    for k in ['DD', 'VD', 'DC', 'VC']:
        if k in s and np.abs(s[k]).max() > 1e-6:
            a.plot(o, s[k], lw=1.3, ls='--' if k in ('DC', 'VC') else '-', color=COL[k], label=LAB[k])
    a.set_xlim(0.4, 1.9)
    a.set_ylim(0, 1.35 * tot[(o > 0.4) & (o < 1.9)].max())
    a.set_xlabel('photon energy (eV)')
    a.set_title(title, fontsize=8)


def main():
    files = [('transition_decomp_4x4.json', 'one vacancy, $4\\times4$', None),
             ('decomp_vert.json', 'top and bottom, unrelaxed', None),
             ('decomp_vert_relaxed.json', 'top and bottom, relaxed', 'relaxed')]
    files = [f for f in files if os.path.exists(os.path.join(D, f[0]))]
    fig, ax = plt.subplots(1, len(files), figsize=(2.45 * len(files) + 0.4, 2.7), squeeze=False)
    for i, (fn, title, kind) in enumerate(files):
        t = json.load(open(os.path.join(D, fn)))
        gap = t['cbm'] - t['vbm']
        panel(ax[0, i], t, gap, title)
        F.panel_label(ax[0, i], '(%s)' % 'abc'[i])
    ax[0, 0].set_ylabel(r'$\sigma/\sigma_0$')
    h, l = ax[0, 0].get_legend_handles_labels()
    for a in ax[0, 1:]:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, fontsize=6.8, loc='upper center', ncol=min(5, len(l)), handlelength=2.0,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = os.path.join(os.path.dirname(__file__), '..', 'figures', 'figS_decomp.pdf')
    fig.savefig(out); print('wrote', out)


if __name__ == '__main__':
    main()

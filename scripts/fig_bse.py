"""Figure: effect of the electron-hole attraction (model Bethe-Salpeter equation).

(a) Pristine layer in hBN: conductivity with and without the electron-hole
    interaction (same quasiparticle gap); the measured A-exciton energy is
    marked.
(b) Relaxed single vacancy and relaxed top-and-bottom pair: conductivity per
    vacancy after subtracting the pristine layer, with and without the
    interaction.
(c) Absorption per vacancy in the sub-gap window, with and without the
    interaction, for the relaxed structures.
Reads data/bse_results.json and data/bse_spectra.npz.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import figstyle as F
import matplotlib.pyplot as plt

D = os.path.join(os.path.dirname(__file__), '..', 'data')
EXP_A = 1.939   # A exciton of hBN/MoS2/hBN, Goryca et al. 2019
ENV = 'hBN'


def main():
    res = json.load(open(os.path.join(D, 'bse_results.json')))
    sp = np.load(os.path.join(D, 'bse_spectra.npz'))
    om = sp['omega']
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.55), gridspec_kw=dict(width_ratios=[1, 1.15, 0.9]))

    a = ax[0]
    pn = 'prim_rel_k30'
    a.plot(om, sp[f'{pn}__{ENV}__ip'], color=F.C['gray'], lw=1.1, ls='--', label='without attraction')
    a.plot(om, sp[f'{pn}__{ENV}'], color=F.C['navy'], lw=1.3, label='with attraction')
    a.axvline(EXP_A, color=F.C['red'], lw=0.8, ls=':')
    top = 1.15 * sp[f'{pn}__{ENV}'][(om > 1.7) & (om < 2.3)].max()
    a.text(EXP_A - 0.03, 0.97 * top, 'measured\nA exciton', color=F.C['red'], fontsize=7, ha='right', va='top')
    a.set_xlim(1.6, 2.4); a.set_ylim(0, top)
    a.set_xlabel('photon energy (eV)'); a.set_ylabel(r'$\sigma/\sigma_0$')
    a.legend(loc='upper right', fontsize=6.8, handlelength=1.5, frameon=False, bbox_to_anchor=(1.03, 1.02))
    a.set_title('pristine layer', fontsize=8)
    F.panel_label(a, '(a)')

    b = ax[1]
    P = sp[f'{pn}__{ENV}']; P0 = sp[f'{pn}__{ENV}__ip']
    sel = [('single_rel', 'single vacancy', F.C['navy']), ('vert_rel', 'top and bottom pair', F.C['orange'])]
    ymax = 0
    EA = res['pristine'][f'{pn}/{ENV}']['A_exciton']
    hi = EA - 0.13   # close to the A exciton the subtraction of the layer is not meaningful
    for name, lab, col in sel:
        if f'{name}__{ENV}' not in sp:
            continue
        r = res['defects'][name]
        f = r['area'] / r['nvac']
        y = (sp[f'{name}__{ENV}'] - P) * f
        y0 = (sp[f'{name}__{ENV}__ip'] - P0) * f
        m = om < hi
        b.plot(om[m], y[m], color=col, lw=1.3, label=lab + ', with')
        b.plot(om[m], y0[m], color=col, lw=1.0, ls='--', label=lab + ', without')
        ymax = max(ymax, y[m].max(), y0[m].max())
    wb = res['defects']['single_rel'][ENV]['window_bse']
    b.axvspan(wb, 2.1, color=F.C['gray'], alpha=0.12, lw=0)
    b.axvline(EA, color=F.C['gray'], lw=0.8, ls=':')
    b.text(EA - 0.015, 1.4 * ymax, 'A', fontsize=7, color=F.C['gray'], ha='right', va='top')
    b.set_xlim(0.9, 2.05); b.set_ylim(0, 1.45 * ymax)
    b.set_xlabel('photon energy (eV)'); b.set_ylabel(r'$\sigma A_{\mathrm{cell}}$ per vacancy ($\sigma_0$ Å$^2$)')
    b.legend(loc='upper left', fontsize=6.3, handlelength=1.8, ncol=1, frameon=False)
    b.set_title('relaxed vacancies, after subtracting the layer', fontsize=8)
    F.panel_label(b, '(b)')

    c = ax[2]
    names = [('single_rel', 'single'), ('pair1_rel', 'pair,\n1st neighbors'), ('vert_rel', 'pair,\ntop and\nbottom')]
    names = [n for n in names if n[0] in res['defects']]
    x = np.arange(len(names)); w = 0.36
    kip = [res['defects'][n][ENV]['kappa_ip_scissor'] for n, _ in names]
    kb = [res['defects'][n][ENV]['kappa_bse'] for n, _ in names]
    c.bar(x - w / 2, kip, w, color='white', edgecolor=F.C['gray'], hatch='////', lw=0.8, label='without')
    c.bar(x + w / 2, kb, w, color=F.C['navy'], label='with')
    for i in range(len(names)):
        c.text(x[i] - w / 2, kip[i] + 1, f'{kip[i]:.0f}', ha='center', fontsize=6.8)
        c.text(x[i] + w / 2, kb[i] + 1, f'{kb[i]:.0f}', ha='center', fontsize=6.8)
    c.set_xticks(x); c.set_xticklabels([l for _, l in names], fontsize=7)
    c.set_ylabel(r'$\kappa$ ($\sigma_0$ eV Å$^2$)')
    c.set_ylim(0, 1.35 * max(kip + kb))
    c.legend(loc='upper left', fontsize=6.8, ncol=2, handlelength=1.4, columnspacing=0.8)
    c.set_title('absorption per vacancy', fontsize=8)
    F.panel_label(c, '(c)')
    fig.tight_layout(w_pad=0.9)
    out = os.path.join(os.path.dirname(__file__), '..', 'figures', 'fig_bse.pdf')
    fig.savefig(out); print('wrote', out)


if __name__ == '__main__':
    main()

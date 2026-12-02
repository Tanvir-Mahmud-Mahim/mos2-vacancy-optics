"""Figure: effect of the electron-hole interaction (model Bethe-Salpeter equation).

(a) Pristine layer in hBN: conductivity without the electron-hole
    interaction and with it (attraction and exchange, same quasiparticle
    gap); the measured A-exciton energy is marked.
(b) Relaxed single vacancy: conductivity per vacancy after subtracting the
    pristine layer, without interaction, with the attraction only, and with
    attraction and exchange (vacancy levels corrected with HSE06 in all three).
(c) Absorption per vacancy in the sub-gap window for the relaxed structures,
    for the same three cases.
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
PN = 'prim_rel_k30'


def main():
    res = json.load(open(os.path.join(D, 'bse_results.json')))
    sp = np.load(os.path.join(D, 'bse_spectra.npz'))
    om = sp['omega']
    var = res['variants']
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.6), gridspec_kw=dict(width_ratios=[1, 1.15, 0.95]))

    a = ax[0]
    a.plot(om, sp[f'{PN}__{ENV}__ip'], color=F.C['gray'], lw=1.1, ls='--', label='no interaction')
    a.plot(om, sp[f'{PN}__{ENV}'], color=F.C['navy'], lw=1.3, label='with interaction')
    a.axvline(EXP_A, color=F.C['red'], lw=0.8, ls=':')
    top = 1.15 * sp[f'{PN}__{ENV}'][(om > 1.7) & (om < 2.3)].max()
    a.text(EXP_A - 0.03, 0.97 * top, 'measured\nA exciton', color=F.C['red'], fontsize=7, ha='right', va='top')
    a.set_xlim(1.6, 2.4); a.set_ylim(0, top)
    a.set_xlabel('photon energy (eV)'); a.set_ylabel(r'$\sigma/\sigma_0$')
    a.legend(loc='upper right', fontsize=6.8, handlelength=1.5, frameon=False, bbox_to_anchor=(1.03, 1.02))
    a.set_title('pristine layer', fontsize=8)
    F.panel_label(a, '(a)')

    b = ax[1]
    name = 'single_rel'
    r = res['defects'][name]
    f = r['area'] / r['nvac']
    EA = res['pristine'][f'{PN}/{ENV}']['A_exciton']
    EA_d = var['direct']['pristine'][f'{PN}/{ENV}']['A_exciton']
    curves = [
        (sp[f'{name}__{ENV}__ip'] - sp[f'{PN}__{ENV}__ip'], EA, F.C['gray'], '--', 1.0, 'no interaction'),
        (sp[f'direct__{name}__{ENV}'] - sp[f'direct__{PN}__{ENV}'], EA_d, F.C['orange'], '-', 1.1, 'attraction only'),
        (sp[f'{name}__{ENV}'] - sp[f'{PN}__{ENV}'], EA, F.C['navy'], '-', 1.4, 'attraction and exchange'),
    ]
    ymax = 0
    for y, ea, col, ls, lw, lab in curves:
        m = om < ea - 0.13       # close to the A exciton the subtraction of the layer is not meaningful
        b.plot(om[m], y[m] * f, color=col, ls=ls, lw=lw, label=lab)
        ymax = max(ymax, (y[m] * f).max())
    wb = r[ENV]['window_bse']
    b.axvspan(wb, 2.2, color=F.C['gray'], alpha=0.12, lw=0)
    b.axvline(EA, color=F.C['gray'], lw=0.8, ls=':')
    b.text(EA - 0.015, 1.4 * ymax, 'A', fontsize=7, color=F.C['gray'], ha='right', va='top')
    b.set_xlim(0.9, 2.05); b.set_ylim(0, 1.45 * ymax)
    b.set_xlabel('photon energy (eV)'); b.set_ylabel(r'$\sigma A_{\mathrm{cell}}$ per vacancy ($\sigma_0$ Å$^2$)')
    b.legend(loc='upper left', fontsize=6.5, handlelength=1.8, frameon=False)
    b.set_title('relaxed single vacancy', fontsize=8)
    F.panel_label(b, '(b)')

    c = ax[2]
    names = [('single_rel', 'single'), ('pair1_rel', 'pair,\n1st neighbors'), ('vert_rel', 'pair,\ntop and\nbottom')]
    names = [n for n in names if n[0] in res['defects']]
    x = np.arange(len(names)); w = 0.26
    kip = [res['defects'][n][ENV]['kappa_ip_scissor'] for n, _ in names]
    kd = [var['direct']['defects'][n][ENV]['kappa_bse'] for n, _ in names]
    kf = [res['defects'][n][ENV]['kappa_bse'] for n, _ in names]
    c.bar(x - w, kip, w, color='white', edgecolor=F.C['gray'], hatch='////', lw=0.8, label='no interaction')
    c.bar(x, kd, w, color=F.C['orange'], label='attraction only')
    c.bar(x + w, kf, w, color=F.C['navy'], label='attraction and exchange')
    for i in range(len(names)):
        for dx, val in ((-w, kip[i]), (0, kd[i]), (w, kf[i])):
            c.text(x[i] + dx, val + 1, f'{val:.0f}', ha='center', fontsize=6.3)
    c.set_xticks(x); c.set_xticklabels([l for _, l in names], fontsize=7)
    c.set_ylabel(r'$\kappa$ ($\sigma_0$ eV Å$^2$)')
    c.set_ylim(0, 1.55 * max(kip + kd + kf))
    c.legend(loc='upper right', fontsize=6.3, handlelength=1.3, frameon=False)
    c.set_title('absorption per vacancy', fontsize=8)
    F.panel_label(c, '(c)')
    fig.tight_layout(w_pad=0.9)
    out = os.path.join(os.path.dirname(__file__), '..', 'figures', 'fig_bse.pdf')
    fig.savefig(out); print('wrote', out)


if __name__ == '__main__':
    main()

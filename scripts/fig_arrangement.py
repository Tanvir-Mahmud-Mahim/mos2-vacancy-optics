"""Figure: vacancy arrangement and random displacements in 5x5 cells.

(a) Absorption per vacancy relative to the single vacancy, against the
    closest vacancy-vacancy distance, for pairs and triples (filled markers:
    relaxed structures, relative to the relaxed single vacancy).
(b) Conductivity per vacancy for selected arrangements.
(c) Absorption per vacancy relative to the unperturbed single vacancy,
    against the standard deviation of the random displacements.
Reads data/arrangement.json and the runs in RUN (default data/exact/arr).
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import figstyle as F
import matplotlib.pyplot as plt

D = os.path.join(os.path.dirname(__file__), '..', 'data')
RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, 'exact', 'arr')


def main():
    ar = json.load(open(os.path.join(D, 'arrangement.json')))
    R = ar['rows']; gap = ar['gap']
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.5))

    a = ax[0]
    a.axhline(1.0, color='0.6', lw=0.8, ls='--')
    pairs = [k for k in ['pair_s1', 'pair_s2', 'pair_s3', 'pair_s4'] if k in R]
    a.plot([R[k]['dmin'] for k in pairs], [R[k]['ratio'] for k in pairs], 'o-',
           color=F.C['navy'], mfc='white', ms=4.5, lw=1.0, label='pairs, same layer')
    if 'pair_vert' in R:
        a.plot([R['pair_vert']['dmin']], [R['pair_vert']['ratio']], 's', color=F.C['orange'],
               mfc='white', ms=5, label='pair, top and bottom')
    tri = [k for k in ['tri_compact', 'tri_line', 'tri_spread'] if k in R]
    a.plot([R[k]['dmin'] for k in tri], [R[k]['ratio'] for k in tri], 'D', color=F.C['red'],
           mfc='white', ms=4.5, label='triples')
    # relaxed structures (filled markers, shifted 0.3 Å to the right for clarity),
    # each relative to the relaxed single vacancy
    rel = [('pair_s1_relaxed', 'o', F.C['navy']), ('pair_vert_relaxed', 's', F.C['orange']),
           ('tri_compact_relaxed', 'D', F.C['red'])]
    have = False
    for k, mk, col in rel:
        if k in R:
            a.plot([R[k]['dmin'] + 0.3], [R[k]['ratio']], mk, color=col, ms=4.5)
            have = True
    if 'pair_vert_relaxed' in R and 'pair_vert' in R:
        a.annotate('', xy=(R['pair_vert']['dmin'] + 0.3, R['pair_vert_relaxed']['ratio'] + 0.08),
                   xytext=(R['pair_vert']['dmin'] + 0.05, R['pair_vert']['ratio'] - 0.08),
                   arrowprops=dict(arrowstyle='->', color=F.C['orange'], lw=0.8))
        a.text(R['pair_vert']['dmin'] + 0.55, R['pair_vert_relaxed']['ratio'],
               'top and bottom, relaxed', fontsize=6.6, color=F.C['orange'], va='center')
    if have:
        a.plot([], [], 'o', color='0.3', ms=4.5, label='filled: relaxed')
    a.set_xlabel(r'closest vacancy distance $d_{\min}$ (Å)')
    a.set_ylabel(r'$\kappa$ / $\kappa_{\mathrm{single}}$')
    ys = [R[k]['ratio'] for k in pairs + tri + (['pair_vert'] if 'pair_vert' in R else [])]
    a.set_xlim(2.6, 9.3)
    a.set_ylim(0, max(1.6, 1.45 * max(ys)))
    a.legend(fontsize=6.6, loc='upper right', handlelength=1.4)
    F.panel_label(a, '(a)')

    b = ax[1]
    b.axvspan(0.15, gap - 0.2, color='0.93', lw=0, zorder=0)
    sel = [('single', 'single', F.C['navy'], '-'), ('pair_s1', 'pair, 1st neighbors', F.C['red'], '-'),
           ('pair_vert', 'pair, top and bottom', F.C['orange'], '--'),
           ('tri_compact', 'triple, compact', F.C['green'], '-.'),
           ('pair_vert_relaxed', 'pair, top and bottom, relaxed', F.C['purple'], ':')]
    ymax = 0
    for k, lab, c, ls in sel:
        f = os.path.join(RUN, k + '.npz')
        if not os.path.exists(f):
            continue
        d = np.load(f)
        y = d['sigma'] * d['area'] / max(len(d['removed']), 1)
        ymax = max(ymax, y[d['omega'] < gap - 0.2].max())
        b.plot(d['omega'], y, lw=1.4, ls=ls, color=c, label=lab)
    b.set_xlim(0.05, gap - 0.1); b.set_ylim(0, 1.55 * ymax)
    b.set_xlabel('photon energy (eV)')
    b.set_ylabel(r'$\sigma A_{\mathrm{cell}}$ per vacancy ($\sigma_0$ Å$^2$)')
    b.legend(fontsize=6.6, loc='upper left', handlelength=1.8)
    F.panel_label(b, '(b)')

    c = ax[2]
    c.axhline(1.0, color='0.6', lw=0.8, ls='--')
    groups = [('single', ['single', 'single_r02a', 'single_r02b', 'single_r04a', 'single_r04b'], F.C['navy'], 'o'),
              ('pair, 1st neighbors', ['pair_s1', 'pair_s1_r02'], F.C['red'], 's'),
              ('pair, 4th neighbors', ['pair_s4', 'pair_s4_r02'], F.C['teal'], '^'),
              ('triple, compact', ['tri_compact', 'tri_compact_r02'], F.C['green'], 'D')]
    k1 = R['single']['kappa']
    allv = []
    for lab, keys, col, mk in groups:
        xs = [R[k]['rattle'] for k in keys if k in R]
        ys = [R[k]['kappa'] / k1 for k in keys if k in R]
        allv += ys
        c.plot(xs, ys, mk, color=col, mfc='white', ms=4.5, label=lab)
    if 'single_relaxed' in R:
        v = R['single_relaxed']['kappa'] / k1; allv.append(v)
        c.plot([0.007], [v], '*', color=F.C['purple'], ms=7, label='single, relaxed')
    c.set_xlim(-0.006, 0.046)
    c.set_xticks([0, 0.02, 0.04])
    c.set_xlabel('displacement amplitude (Å)')
    c.set_ylabel(r'$\kappa$ / $\kappa_{\mathrm{single}}$')
    c.set_ylim(0, max(1.6, 1.5 * max(allv)))
    c.legend(fontsize=6.3, loc='upper left', handlelength=1.0, ncol=2, columnspacing=0.6)
    F.panel_label(c, '(c)')
    fig.tight_layout(w_pad=0.8)
    out = os.path.join(os.path.dirname(__file__), '..', 'figures', 'fig_arrangement.pdf')
    fig.savefig(out); print('wrote', out)


if __name__ == '__main__':
    main()

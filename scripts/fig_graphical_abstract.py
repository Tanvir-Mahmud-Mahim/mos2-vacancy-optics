"""Graphical abstract.

(a) Top view of monolayer MoS2 with one sulfur vacancy.
(b) The energy levels the vacancy adds inside the band gap, with the two
    kinds of sub-gap transitions and their shares of the absorption
    (4x4 cell).
(c) Absorption per vacancy against the vacancy separation: the supercell
    size effect and its convergence.
(d) Absorption per vacancy for different vacancy arrangements in 5x5
    cells, relative to a single vacancy (hatched: relaxed structures,
    relative to the relaxed single vacancy).
All numbers are read from data/ (size_convergence.json,
transition_decomp_4x4.json, arrangement.json).
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import figstyle as F
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch

D = os.path.join(os.path.dirname(__file__), '..', 'data')
MO, S_COL = '#7b5cb0', '#e8b400'
RAD = 2.15


def lattice(ax):
    a1 = np.array([1.0, 0]); a2 = np.array([0.5, np.sqrt(3) / 2])
    s_off = (a1 + a2) / 3
    vac = s_off.copy(); c0 = vac
    mos, ss = [], []
    for i in range(-5, 6):
        for j in range(-5, 6):
            m = i * a1 + j * a2
            if np.linalg.norm(m - c0) < RAD:
                mos.append(m)
            s = m + s_off
            if np.linalg.norm(s - c0) < RAD:
                ss.append(s)
    nn = 1 / np.sqrt(3)
    for m in mos:
        for s in ss:
            if abs(np.linalg.norm(m - s) - nn) < 1e-6 and np.linalg.norm(s - vac) > 1e-6:
                ax.plot([m[0], s[0]], [m[1], s[1]], color='0.6', lw=0.8, zorder=1)
    for m in mos:
        ax.add_patch(Circle(m, 0.16, color=MO, ec='k', lw=0.4, zorder=3))
    for s in ss:
        if np.linalg.norm(s - vac) < 1e-6:
            ax.add_patch(Circle(s, 0.13, fill=False, ls='--', lw=1.1, ec='k', zorder=3))
        else:
            ax.add_patch(Circle(s, 0.13, color=S_COL, ec='k', lw=0.4, zorder=3))
    ax.annotate('S vacancy', xy=vac + np.array([0.1, 0.11]), xytext=(c0[0] + 0.9, c0[1] + 2.35),
                fontsize=8, ha='left', va='center', arrowprops=dict(arrowstyle='-', lw=0.7))
    y0 = c0[1] - 2.5
    ax.add_patch(Circle((c0[0] - 1.9, y0), 0.15, color=MO, ec='k', lw=0.4))
    ax.text(c0[0] - 1.67, y0, 'Mo', va='center', fontsize=8)
    ax.add_patch(Circle((c0[0] - 0.85, y0), 0.12, color=S_COL, ec='k', lw=0.4))
    ax.text(c0[0] - 0.66, y0, 'S', va='center', fontsize=8)
    ax.set_xlim(c0[0] - 2.25, c0[0] + 2.25); ax.set_ylim(c0[1] - 2.75, c0[1] + 2.55)
    ax.set_aspect('equal'); ax.axis('off')


def levels(ax, sc, td):
    gap = sc['gap']; lv = sc['rows'][-1]['levels']
    occ = lv[0]['mean']; emp = float(np.mean([l['mean'] for l in lv[1:]]))
    tot = td['a_sub_total']
    fdd = 100 * td['a_sub_by_class']['DD'] / tot; fvd = 100 * td['a_sub_by_class']['VD'] / tot
    ax.add_patch(Rectangle((0, -0.5), 1, 0.5, color='#c6dbef', lw=0))
    ax.add_patch(Rectangle((0, gap), 1, 0.45, color='#fdd9b5', lw=0))
    ax.text(0.5, -0.27, 'valence\nband', ha='center', va='center', fontsize=7)
    ax.text(0.5, gap + 0.22, 'conduction\nband', ha='center', va='center', fontsize=7)
    ax.plot([0.08, 0.92], [occ, occ], color='k', lw=1.6)
    ax.plot([0.08, 0.92], [emp, emp], color='k', lw=1.6, ls=(0, (3, 1.5)))
    ax.text(0.92, occ + 0.03, 'filled', fontsize=7, va='bottom', ha='right')
    ax.text(0.92, emp + 0.03, 'empty (2)', fontsize=7, va='bottom', ha='right')
    for x0, y0, c, lab in [(0.22, occ, F.C['red'], f'{fdd:.0f}%'), (0.62, -0.03, F.C['blue'], f'{fvd:.0f}%')]:
        ax.add_patch(FancyArrowPatch((x0, y0 + 0.03), (x0, emp - 0.03), arrowstyle='-|>',
                                     mutation_scale=8, lw=1.3, color=c))
        ax.text(x0 + 0.04, 0.5 * (y0 + emp), lab, color=c, fontsize=7.5, va='center')
    ax.set_xlim(0, 1); ax.set_ylim(-0.5, gap + 0.45)
    ax.set_xticks([]); ax.set_ylabel('energy above valence-band top (eV)', fontsize=8)
    ax.set_title('levels in the gap', fontsize=8.5)


def main():
    sc = json.load(open(os.path.join(D, 'size_convergence.json')))
    td = json.load(open(os.path.join(D, 'transition_decomp_4x4.json')))
    ar = json.load(open(os.path.join(D, 'arrangement.json')))
    fig = plt.figure(figsize=(7.4, 2.7))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 0.6, 1.0, 1.35], wspace=0.6,
                          left=0.01, right=0.995, bottom=0.2, top=0.86)
    a0 = fig.add_subplot(gs[0]); lattice(a0)
    a0.set_title('MoS$_2$, top view', fontsize=8.5)
    a1 = fig.add_subplot(gs[1]); levels(a1, sc, td)

    b = fig.add_subplot(gs[2])
    rows = sc['rows']; L = [r['L'] for r in rows]; k = np.array([r['kappa'] for r in rows])
    ref = k[-1]
    b.axhspan(ref * 0.98, ref * 1.02, color='0.88', lw=0, zorder=0)
    b.plot(L, k, 'o-', color=F.C['navy'], mfc='white', ms=5, lw=1.2, zorder=3)
    for r, x, y in zip(rows, L, k):
        b.text(x, y + 1.3, f"{r['N']}$\\times${r['N']}", ha='center', fontsize=7)
    b.set_ylim(25, 42); b.set_xlim(8, 20.8)
    b.set_xlabel('vacancy separation (Å)')
    b.set_ylabel(r'absorption per vacancy' + '\n' + r'($\sigma_0$ eV Å$^2$)', fontsize=8)
    b.text(20.4, 26.3, f'converged value {ref:.1f} ± 2%', ha='right', fontsize=7.5)
    b.set_title('supercell size effect', fontsize=8.5)

    c = fig.add_subplot(gs[3])
    R = ar['rows']
    keys = [('tri_compact', 'triple,\nclose'), ('pair_s1', 'pair,\n3.2 Å'), ('single', 'single'),
            ('pair_s2', 'pair,\n5.5 Å'), ('pair_s4', 'pair,\n8.4 Å'), ('pair_vert', 'pair,\ntop and\nbottom')]
    v = [R[kk]['ratio'] for kk, _ in keys]
    cols = [F.C['red'] if x < 0.97 else (F.C['green'] if x > 1.3 else F.C['teal']) for x in v]
    cols[2] = F.C['gray']
    w = 0.38
    for i, (kk, _) in enumerate(keys):
        rk = kk + '_relaxed'
        if rk in R:
            # unrelaxed (solid) and relaxed (hatched) side by side
            c.bar(i - w / 2, v[i], color=cols[i], width=w)
            if abs(v[i] - R[rk]['ratio']) > 0.3:   # label only where the two differ strongly
                c.text(i - w / 2, v[i] + 0.04, f'{v[i]:.2f}', ha='center', fontsize=7)
            vr = R[rk]['ratio']
            cr = F.C['red'] if vr < 0.97 else (F.C['green'] if vr > 1.3 else F.C['teal'])
            c.bar(i + w / 2, vr, color='white', edgecolor=cr, hatch='/////', lw=0.8, width=w)
            if abs(v[i] - vr) > 0.3:
                c.text(i + w / 2 + 0.12, vr + 0.04, f'{vr:.2f}', ha='center', fontsize=7)
        else:
            c.bar(i, v[i], color=cols[i], width=0.65)
            c.text(i, v[i] + 0.04, f'{v[i]:.2f}', ha='center', fontsize=7)
    from matplotlib.patches import Patch
    c.legend(handles=[Patch(facecolor='0.55', label='unrelaxed'),
                      Patch(facecolor='white', edgecolor='0.4', hatch='/////', label='relaxed')],
             fontsize=6.8, loc='upper left', frameon=False, handlelength=1.4)
    c.axhline(1, color='0.4', lw=0.8, ls='--')
    c.set_xticks(range(len(v))); c.set_xticklabels([l for _, l in keys], fontsize=7)
    c.set_ylim(0, 2.0); c.set_ylabel('absorption per vacancy,\nrelative to single', fontsize=8)
    c.set_title('vacancy arrangement (5$\\times$5 cells)', fontsize=8.5)
    for ax, lab, x in [(a0, '(a)', -0.05), (a1, '(b)', -0.55), (b, '(c)', -0.32), (c, '(d)', -0.25)]:
        ax.text(x, 1.07, lab, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')
    out = os.path.join(os.path.dirname(__file__), '..', 'figures', 'graphical_abstract.pdf')
    fig.savefig(out, bbox_inches=None); fig.savefig(out.replace('.pdf', '.png'), dpi=300, bbox_inches=None)
    print('wrote', out, 'levels', round(sc['rows'][-1]['levels'][0]['mean'], 2))


if __name__ == '__main__':
    main()

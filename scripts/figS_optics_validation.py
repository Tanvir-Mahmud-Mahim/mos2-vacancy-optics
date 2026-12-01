"""Supplementary figure: validation of the exact Kubo optics.

(a) Nearest-neighbor tight-binding graphene: the method returns the
    universal sheet conductivity sigma_0 = e^2/4hbar (no free parameters).
(b) Pristine MoS2: primitive cell on a 24x24 k-mesh and 4x4 supercell on
    the equivalent 6x6 mesh give the same spectrum.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import figstyle as F
import matplotlib.pyplot as plt
from mos2hamop.optics_exact import sigma

RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', 'data', 'exact')


def graphene(n=240, t=2.7, acc=1.42, om=np.linspace(0.3, 3.0, 28), eta=0.05):
    a1 = np.array([1.5 * acc, np.sqrt(3) / 2 * acc, 0]); a2 = np.array([1.5 * acc, -np.sqrt(3) / 2 * acc, 0])
    dl = [np.array([acc, 0, 0]), np.array([-acc / 2, np.sqrt(3) / 2 * acc, 0]),
          np.array([-acc / 2, -np.sqrt(3) / 2 * acc, 0])]
    area = abs(np.cross(a1, a2)[2])
    B = 2 * np.pi * np.linalg.inv(np.array([a1, a2, [0, 0, 1]])).T

    def H(k):
        f = sum(np.exp(1j * k @ d) for d in dl)
        return np.array([[0, -t * f], [-t * np.conj(f), 0]])
    h = 1e-4
    kd = []
    for i in range(n):
        for j in range(n):
            k = (i / n) * B[0] + (j / n) * B[1]
            dH = [(H(k + [h, 0, 0]) - H(k - [h, 0, 0])) / (2 * h),
                  (H(k + [0, h, 0]) - H(k - [0, h, 0])) / (2 * h)]
            kd.append(dict(H=H(k), S=np.eye(2), dH=dH, dS=[np.zeros((2, 2))] * 2))
    s, _ = sigma(kd, area, om, mu=0.0, eta=eta)
    return om, s


def main():
    fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.5))
    om, s = graphene()
    a = ax[0]
    a.axhline(1.0, color='0.6', lw=0.8, ls='--')
    a.plot(om, s, 'o-', ms=3, lw=1.0, color=F.C['navy'], mfc='white')
    a.set_ylim(0, 1.5)
    a.set_xlabel('photon energy (eV)')
    a.set_ylabel(r'$\sigma/\sigma_0$')
    a.text(0.97, 0.08, 'graphene, tight binding', transform=a.transAxes,
           ha='right', fontsize=7.5)
    F.panel_label(a, '(a)')
    b = ax[1]
    p = np.load(os.path.join(RUN, 'prim.npz')); q = np.load(os.path.join(RUN, 'prist_4x4.npz'))
    b.plot(p['omega'], p['sigma'], lw=1.6, color=F.C['blue'], label=r'primitive cell, 24$\times$24')
    b.plot(q['omega'], q['sigma'], lw=1.0, ls='--', color=F.C['red'], label=r'4$\times$4 cell, 6$\times$6')
    b.set_xlim(1.0, 3.0); b.set_ylim(bottom=0)
    b.set_xlabel('photon energy (eV)')
    b.set_ylabel(r'$\sigma/\sigma_0$')
    b.legend(fontsize=7, loc='upper left', handlelength=1.6)
    F.panel_label(b, '(b)')
    fig.tight_layout(w_pad=1.5)
    out = os.path.join(os.path.dirname(__file__), '..', 'figures', 'figS_optics_validation.pdf')
    fig.savefig(out)
    print('wrote', out, 'graphene sigma/sigma0 range', s.min().round(3), s.max().round(3))


if __name__ == '__main__':
    main()

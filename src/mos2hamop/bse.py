"""Model Bethe-Salpeter equation on top of the DFT (LCAO) states.

The electron-hole interaction is the screened Coulomb interaction of a thin
layer (Rytova-Keldysh form),

    W(Q) = 2 pi e^2 / ( |Q| (eps_env + 2 pi chi2d |Q|) ),

acting between transition densities that are reduced to charges on the atoms
(Loewdin populations; each charge is spread as a Gaussian of width `sigma`).
Only the direct (screened) term is kept and the Tamm-Dancoff approximation
is used, as in tight-binding Bethe-Salpeter calculations of MoS2 (Ridolfi et
al., Phys. Rev. B 97, 205409 (2018)). Quasiparticle corrections enter as a
rigid shift `scissor` of all empty states.

Units: energies in eV, lengths in Angstrom, e^2 = 14.399645 eV Angstrom.
The optical conductivity is in units of sigma_0 = e^2 / (4 hbar) and, with
the kernel switched off and no scissor, equals optics_exact.sigma.
"""
import numpy as np
from scipy.linalg import eigh

E2 = 14.399645  # e^2 in eV * Angstrom


def lowdin_half(S):
    s, U = eigh(0.5 * (S + S.conj().T))
    return (U * np.sqrt(s)) @ U.conj().T


def collect(calc, kpts_scaled, window=(1.0, 1.0), delta=1e-3, edges=None, omega=None, chunk=None):
    """Active states and matrix elements at each k-point.

    window: (below VBM, above CBM) in eV, measured from the band edges
    `edges` = (vbm, cbm) of the pristine layer (DFT energies, same reference
    as the calculation); states in between (defect levels) are always kept.
    Returns a dict with, per k: energies, occupations, Loewdin coefficients of
    the active states, and the velocity-type matrix elements M_x, M_y between
    occupied and empty active states (eV Angstrom, as in optics_exact).
    """
    from . import optics_exact as OX
    ef = calc.get_fermi_level()
    vbm, cbm = edges
    out = []
    kpts_scaled = np.asarray(kpts_scaled)
    if chunk is None:
        chunk = 1 if calc.wfs.setups.nao > 900 else max(1, 4000 // calc.wfs.setups.nao)
    kds = []
    for k in kpts_scaled:
        if not kds:
            i0 = len(out)
            kds = OX.exact_k_data(calc, kpts_scaled[i0:i0 + chunk], delta=delta)
        kd = kds.pop(0)
        e, c = OX.solve(kd['H'], kd['S'])
        sel = np.nonzero((e > vbm - window[0]) & (e < cbm + window[1]))[0]
        occ = e[sel] < ef
        cs = c[:, sel]
        d = lowdin_half(kd['S']) @ cs
        iv, ic = np.nonzero(occ)[0], np.nonzero(~occ)[0]
        M = []
        for dH, dS in zip(kd['dH'], kd['dS']):
            Hm = cs[:, iv].conj().T @ dH @ cs[:, ic]
            Sm = cs[:, iv].conj().T @ dS @ cs[:, ic]
            Em = 0.5 * (e[sel][iv][:, None] + e[sel][ic][None, :])
            M.append(Hm - Em * Sm)
        out.append(dict(k=np.asarray(k), kc=kd['k'], e=e[sel], occ=occ, d=d, M=np.array(M)))
        if omega is not None:
            # reference: independent-particle conductivity from all states (optics_exact.sigma)
            area = abs(np.linalg.det(calc.atoms.cell.array[:2, :2]))
            s_ip, _ = OX.sigma([kd], area, omega, ef)
            out[-1]['sigma_ip'] = s_ip
        del kd
    return out


def restrict(data, edges, wv, wc):
    """Keep the active states between wv below the VBM and wc above the CBM."""
    vbm, cbm = edges
    out = []
    for dk in data:
        keep = (dk['e'] > vbm - wv) & (dk['e'] < cbm + wc)
        occ = dk['occ']
        iv_all, ic_all = np.nonzero(occ)[0], np.nonzero(~occ)[0]
        kv = keep[iv_all]; kc = keep[ic_all]
        new = dict(dk)
        new['e'] = dk['e'][keep]
        new['occ'] = occ[keep]
        new['d'] = dk['d'][:, keep]
        new['M'] = dk['M'][:, kv][:, :, kc]
        out.append(new)
    return out


def orbital_atoms(calc):
    idx = []
    for a, setup in enumerate(calc.wfs.setups):
        idx += [a] * setup.nao
    return np.array(idx)


def gvectors(cell, gmax):
    B = 2 * np.pi * np.linalg.inv(cell).T
    b1, b2 = B[0, :2], B[1, :2]
    n = int(np.ceil(gmax / min(np.linalg.norm(b1), np.linalg.norm(b2)))) + 2
    G = np.array([i * b1 + j * b2 for i in range(-n, n + 1) for j in range(-n, n + 1)])
    return G[np.linalg.norm(G, axis=1) <= gmax]


def w_lattice(q, tau, G, area, eps, chi2d, sigma, w0=None):
    """W_ab(q) = (1/A) sum_G W(q+G) exp(-sigma^2 |q+G|^2) exp(i G.(tau_a - tau_b)).

    q: in-plane wavevector (2,), tau: atom positions (Na, 2), G: (nG, 2).
    w0 replaces the singular q+G = 0 term (average over the small cell around 0).
    """
    Q = q[None, :] + G
    qn = np.linalg.norm(Q, axis=1)
    with np.errstate(divide='ignore', invalid='ignore'):
        Wq = 2 * np.pi * E2 / (qn * (eps + 2 * np.pi * chi2d * qn)) * np.exp(-(sigma * qn) ** 2)
    zero = qn < 1e-10
    if zero.any():
        Wq[zero] = 0.0 if w0 is None else w0
    ph = np.exp(1j * (tau @ G.T))                       # (Na, nG): e^{i G.tau_a}
    return (ph * Wq[None, :]) @ ph.conj().T / area       # sum_G e^{iG.tau_a} W e^{-iG.tau_b}


def w0_average(area_cell, nk, eps, chi2d):
    """Average of W(Q) over a disk with the area of one k-point cell."""
    qc = np.sqrt((2 * np.pi) ** 2 / (area_cell * nk) / np.pi)
    r0 = 2 * np.pi * chi2d / eps
    return 4 * np.pi * E2 * np.log(1 + r0 * qc) / (eps * r0 * qc ** 2)


def solve_bse(data, orb_atom, tau, cell, eps=1.0, chi2d=6.6, sigma=0.8, scissor=0.0,
              kernel=True, gmax=None, nstates=None, emax=None):
    """Build and diagonalize the BSE matrix. Returns energies, eigenvectors,
    transition list and the position-type matrix elements."""
    area = abs(np.linalg.det(cell[:2, :2]))
    nk = len(data)
    if gmax is None:
        gmax = 5.0 / sigma
    G = gvectors(cell, gmax)
    na = tau.shape[0]
    # transitions
    trans = []
    for ik, dk in enumerate(data):
        iv, ic = np.nonzero(dk['occ'])[0], np.nonzero(~dk['occ'])[0]
        for a, v in enumerate(iv):
            for b, c in enumerate(ic):
                trans.append((ik, v, c, a, b))
    trans = np.array(trans)
    n = len(trans)
    de = np.array([data[t[0]]['e'][t[2]] - data[t[0]]['e'][t[1]] for t in trans])
    r = np.array([data[t[0]]['M'][:, t[3], t[4]] for t in trans]) / de[:, None]   # (n, 2)
    H = np.diag(de + scissor).astype(complex) if kernel else None
    if kernel:
        # atom-resolved Loewdin coefficients: P[a] sums over the orbitals of atom a
        def pair(dk1, s1, dk2, s2):
            x = dk1['d'][:, s1].conj()[:, :, None] * dk2['d'][:, s2][:, None, :]   # (norb, n1, n2)
            P = np.zeros((na, len(s1), len(s2)), complex)
            np.add.at(P, orb_atom, x)
            return P
        w0 = w0_average(area, nk, eps, chi2d)
        start = {}
        pos = 0
        for ik, dk in enumerate(data):
            nv, nc = dk['occ'].sum(), (~dk['occ']).sum()
            start[ik] = (pos, nv, nc)
            pos += nv * nc
        for ik, dk in enumerate(data):
            iv, ic = np.nonzero(dk['occ'])[0], np.nonzero(~dk['occ'])[0]
            p0, nv, nc = start[ik]
            for jk, dj in enumerate(data):
                if jk < ik:
                    continue
                jv, jc = np.nonzero(dj['occ'])[0], np.nonzero(~dj['occ'])[0]
                q0, mv, mc = start[jk]
                q = (dk['kc'] - dj['kc'])[:2]
                W = w_lattice(q, tau, G, area, eps, chi2d, sigma, w0=w0)
                Pc = pair(dk, ic, dj, jc)          # (na, nc, mc)  conj(c_k) c'_k'
                Pv = pair(dj, jv, dk, iv)          # (na, mv, nv)  conj(v'_k') v_k
                # K[(v,c),(v',c')] = (1/nk) sum_ab Pc[a,c,c'] W_ab Pv[b,v',v]
                X = np.einsum('acd,ab->bcd', Pc, W)
                K = np.einsum('bcd,bev->vced', X, Pv) / nk                    # (nv, nc, mv, mc)
                blk = K.reshape(nv * nc, mv * mc)
                H[p0:p0 + nv * nc, q0:q0 + mv * mc] -= blk
                if jk != ik:
                    H[q0:q0 + mv * mc, p0:p0 + nv * nc] -= blk.conj().T
    if not kernel:
        # no interaction: the transitions themselves are the eigenstates
        order = np.argsort(de)
        w = de[order] + scissor
        keep = w <= emax if emax is not None else np.ones(n, bool)
        return dict(w=w[keep], A=None, order=order[keep], de=de, r=r, trans=trans, nk=nk, area=area,
                    scissor=scissor)
    H = 0.5 * (H + H.conj().T)
    if emax is not None:
        w, A = eigh(H, subset_by_value=(-np.inf, emax), driver='evr')
    elif nstates is None:
        w, A = eigh(H)
    else:
        w, A = eigh(H, subset_by_index=[0, min(nstates, n) - 1])
    return dict(w=w, A=A, de=de, r=r, trans=trans, nk=nk, area=area, scissor=scissor)


def bse_sigma(res, omega, eta=0.08, spin=2.0):
    """In-plane averaged conductivity (units of sigma_0) from the BSE solution."""
    w, A, r = res['w'], res['A'], res['r']
    amp = r[res['order']] if A is None else A.T @ r  # (nS, 2): sum_t A_t^S r_t
    strength = 0.5 * np.sum(np.abs(amp) ** 2, axis=1) * w
    g = np.exp(-0.5 * ((omega[:, None] - w[None, :]) / eta) ** 2) / (eta * np.sqrt(2 * np.pi))
    return spin * 4 * np.pi / res['area'] / res['nk'] * (g @ strength), strength

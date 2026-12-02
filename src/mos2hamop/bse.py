"""Model Bethe-Salpeter equation on top of the DFT (LCAO) states.

The electron-hole interaction is the screened Coulomb interaction of a thin
layer (Rytova-Keldysh form),

    W(Q) = 2 pi e^2 / ( |Q| (eps_env + 2 pi chi2d |Q|) ),

acting between transition densities that are reduced to charges on the atoms
(Loewdin populations; each charge is spread as a Gaussian of width `sigma`).
The Tamm-Dancoff approximation is used, as in tight-binding Bethe-Salpeter
calculations of MoS2 (Ridolfi et al., Phys. Rev. B 97, 205409 (2018)). The
screened (direct) term is always included. The exchange term (bare Coulomb
interaction between the transition densities, without the long-range G = 0
part, singlet excitons) is included either from the charges on the atoms
(`exchange=True`) or, more accurately, from transition densities on the
real-space grid (`exchange='grid'`, data from exchange_collect.py). Quasiparticle
corrections enter as a rigid shift `scissor` of all empty states and,
optionally, as extra shifts `shift` of individual states (for example the
localized vacancy states).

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
        new['idx'] = (dk['idx'] if 'idx' in dk else np.arange(len(dk['e'])))[keep]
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


def load_xgrid(xpkl, data_full):
    """Prepare the transition densities written by exchange_collect.py.

    data_full: the unrestricted 'data' list of the same bse_collect.py run.
    Returns a dict used by solve_bse(exchange='grid')."""
    import pickle
    x = pickle.load(open(xpkl, 'rb'))
    rows, rho = {}, {}
    for ik, val in x['rho'].items():
        if isinstance(val, tuple):            # (pairs of original indices, rho_t(G) of these pairs)
            pairs, R = val
        else:                                 # dense (n_occ, n_empty, nG) in the window of the file
            idx = x['idx'][ik]
            occ = data_full[ik]['occ'][idx]
            iv, ic = idx[occ], idx[~occ]
            pairs = np.array([(v, c) for v in iv for c in ic])
            R = val.reshape(len(iv) * len(ic), -1)
        rows[ik] = {(int(v), int(c)): i for i, (v, c) in enumerate(pairs)}
        rho[ik] = R
    G = x['G']
    L = abs(x['cell'][2, 2])
    gpar = np.linalg.norm(G[:, :2], axis=1)
    gn2 = np.sum(G ** 2, axis=1)
    # Coulomb interaction cut off between periodic images of the layer (slab truncation)
    v = 4 * np.pi * E2 / gn2 * (1 - np.exp(-gpar * L / 2) * np.cos(G[:, 2] * L / 2))
    return dict(rho=rho, rows=rows, v=v, vol=x['vol'], gcut=x['gcut'], win=x['win'])


def solve_bse(data, orb_atom, tau, cell, eps=1.0, chi2d=6.6, sigma=0.8, scissor=0.0,
              kernel=True, gmax=None, nstates=None, emax=None, exchange=False, shift=None, xgrid=None,
              select=None, dtype=complex):
    """Build and diagonalize the BSE matrix. Returns energies, eigenvectors,
    transition list and the position-type matrix elements.

    shift: optional list (one array per k-point, same length as data[k]['e'])
    of extra quasiparticle shifts added to the state energies. The position
    matrix elements r = M / (E_c - E_v) use the DFT energies.
    select: optional list (one per k-point) of boolean matrices (n_occ, n_empty)
    that choose which transitions enter the calculation (default: all)."""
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
                if select is None or select[ik][a, b]:
                    trans.append((ik, v, c, a, b))
    trans = np.array(trans)
    n = len(trans)
    de = np.array([data[t[0]]['e'][t[2]] - data[t[0]]['e'][t[1]] for t in trans])
    r = np.array([data[t[0]]['M'][:, t[3], t[4]] for t in trans]) / de[:, None]   # (n, 2)
    if shift is not None:
        dq = np.array([shift[t[0]][t[2]] - shift[t[0]][t[1]] for t in trans])
    else:
        dq = np.zeros(n)
    H = None
    if kernel:
        H = np.zeros((n, n), dtype)
        H[np.arange(n), np.arange(n)] = de + dq + scissor
    if kernel:
        # atom-resolved Loewdin coefficients: P[a] sums over the orbitals of atom a
        def pair(dk1, s1, dk2, s2):
            x = dk1['d'][:, s1].conj()[:, :, None] * dk2['d'][:, s2][:, None, :]   # (norb, n1, n2)
            P = np.zeros((na, len(s1), len(s2)), complex)
            np.add.at(P, orb_atom, x)
            return P
        w0 = w0_average(area, nk, eps, chi2d)
        # transitions of each k-point: positions in the transition list and (a, b) indices
        rows = {}
        for i, t in enumerate(trans):
            rows.setdefault(int(t[0]), []).append(i)
        rows = {ik: np.array(v) for ik, v in rows.items()}
        for ik in rows:
            dk = data[ik]
            iv, ic = np.nonzero(dk['occ'])[0], np.nonzero(~dk['occ'])[0]
            ri = rows[ik]; ai, bi = trans[ri, 3], trans[ri, 4]
            for jk in rows:
                if jk < ik:
                    continue
                dj = data[jk]
                jv, jc = np.nonzero(dj['occ'])[0], np.nonzero(~dj['occ'])[0]
                rj = rows[jk]; aj, bj = trans[rj, 3], trans[rj, 4]
                q = (dk['kc'] - dj['kc'])[:2]
                W = w_lattice(q, tau, G, area, eps, chi2d, sigma, w0=w0)
                Pc = pair(dk, ic, dj, jc)          # (na, nc, mc)  conj(c_k) c'_k'
                Pv = pair(dj, jv, dk, iv)          # (na, mv, nv)  conj(v'_k') v_k
                # K[(v,c),(v',c')] = (1/nk) sum_ab Pc[a,c,c'] W_ab Pv[b,v',v]
                X = np.einsum('acd,ab->bcd', Pc, W)
                Xs = X[:, bi][:, :, bj]            # (na, ni, nj): c of row i, c' of column j
                Ps = Pv[:, aj][:, :, ai]           # (na, nj, ni): v' of column j, v of row i
                blk = np.einsum('bij,bji->ij', Xs, Ps) / nk
                H[np.ix_(ri, rj)] -= blk
                if jk != ik:
                    H[np.ix_(rj, ri)] -= blk.conj().T
        if exchange == 'grid':
            # transition densities on the real-space grid (exchange_collect.py)
            cx = np.complex64 if dtype == np.complex64 else complex
            X = np.zeros((n, len(xgrid['v'])), cx)
            for i, (ik, v, c, a, b) in enumerate(trans):
                ov, oc = int(data[ik]['idx'][v]), int(data[ik]['idx'][c])
                X[i] = xgrid['rho'][ik][xgrid['rows'][ik][(ov, oc)]]
            XV = X * (2.0 / (nk * xgrid['vol']) * xgrid['v'])[None, :].astype(cx)
            Xh = X.conj().T
            for i0 in range(0, n, 1000):
                H[i0:i0 + 1000] += XV[i0:i0 + 1000] @ Xh
            del X, XV, Xh
        elif exchange:
            # transition charges x_t[a] = sum_{mu on a} conj(d_mu,c) d_mu,v (vertical transitions)
            X = np.zeros((n, na), complex)
            for ik in rows:
                dk = data[ik]
                iv, ic = np.nonzero(dk['occ'])[0], np.nonzero(~dk['occ'])[0]
                x = dk['d'][:, ic].conj()[:, None, :] * dk['d'][:, iv][:, :, None]   # (norb, nv, nc)
                P = np.zeros((na, len(iv), len(ic)), complex)
                np.add.at(P, orb_atom, x)
                ri = rows[ik]
                X[ri] = P[:, trans[ri, 3], trans[ri, 4]].T
            V = w_lattice(np.zeros(2), tau, G, area, 1.0, 0.0, sigma, w0=0.0)   # bare, G = 0 left out
            XV = X @ V.conj()
            for i0 in range(0, n, 2000):
                H[i0:i0 + 2000] += 2.0 / nk * (XV[i0:i0 + 2000] @ X.conj().T)
    if not kernel:
        # no interaction: the transitions themselves are the eigenstates
        order = np.argsort(de + dq)
        w = de[order] + dq[order] + scissor
        keep = w <= emax if emax is not None else np.ones(n, bool)
        return dict(w=w[keep], A=None, order=order[keep], de=de, dq=dq, r=r, trans=trans, nk=nk, area=area,
                    scissor=scissor)
    # H is Hermitian by construction; only its lower triangle is used, in place (memory)
    kw = dict(lower=True, overwrite_a=True, check_finite=False)
    if emax is not None:
        w, A = eigh(H, subset_by_value=(-np.inf, emax), driver='evr', **kw)
    elif nstates is None:
        w, A = eigh(H, **kw)
    else:
        w, A = eigh(H, subset_by_index=[0, min(nstates, n) - 1], **kw)
    del H
    return dict(w=w, A=A, de=de, dq=dq, r=r, trans=trans, nk=nk, area=area, scissor=scissor)


def bse_sigma(res, omega, eta=0.08, spin=2.0):
    """In-plane averaged conductivity (units of sigma_0) from the BSE solution."""
    w, A, r = res['w'], res['A'], res['r']
    amp = r[res['order']] if A is None else A.T @ r  # (nS, 2): sum_t A_t^S r_t
    strength = 0.5 * np.sum(np.abs(amp) ** 2, axis=1) * w
    g = np.exp(-0.5 * ((omega[:, None] - w[None, :]) / eta) ** 2) / (eta * np.sqrt(2 * np.pi))
    return spin * 4 * np.pi / res['area'] / res['nk'] * (g @ strength), strength

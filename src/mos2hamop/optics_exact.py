"""Kubo-Greenwood optics from exact LCAO matrices (no real-space folding).

The velocity operator of a non-orthogonal LCAO basis needs the k-derivatives
of H(k) and S(k). Rebuilding them from real-space blocks of a small
supercell is unreliable when the Hamiltonian range exceeds half of the
Born-von Karman period: blocks from different periodic images are folded
together and assigned a single displacement, which corrupts dH/dk. Here the
derivatives are instead taken by central finite differences of the matrices
that GPAW itself evaluates at k +/- delta (non-self-consistently, from the
converged density), so no folding is involved.

Gauge: GPAW returns H(k) in the lattice gauge, H(k) = sum_R e^{ik.R} H(R).
We transform to the atom-centred gauge,
    H_a(k)_{mu nu} = e^{-ik.tau_mu} H(k)_{mu nu} e^{ik.tau_nu},
in which the position operator is diagonal at the atomic sites (the
standard tight-binding position gauge), and use
    v_nm = <n| dH_a/dk - (e_n + e_m)/2 dS_a/dk |m> / hbar .
The conductivity is averaged over the two in-plane directions (unpolarized
light at normal incidence) and includes the spin degeneracy factor 2.
It is returned in units of sigma_0 = e^2/(4 hbar).
"""
import numpy as np
from scipy.linalg import eigh

KB = 8.617333e-5  # eV/K


def orbital_sites(calc):
    """Cartesian position of the atom that carries each LCAO orbital.

    The positions must be the ones GPAW uses for its Bloch phases. GPAW
    wraps scaled positions into [0, 1), so an atom with a slightly negative
    scaled coordinate (for example after random displacements, or -1e-16
    from rounding) sits one lattice vector away from its ASE position. Using
    the unwrapped ASE position would add a spurious k-dependent phase to
    that atom's orbitals and corrupt dH/dk, so GPAW's own spos_ac is used.
    """
    wfs = calc.wfs
    pos = np.asarray(calc.spos_ac) @ calc.atoms.cell.array
    tau = np.zeros((wfs.setups.nao, 3))
    M = 0
    for a, setup in enumerate(wfs.setups):
        tau[M:M + setup.nao] = pos[a]
        M += setup.nao
    return tau


def atom_gauge(Hk, kc, tau):
    ph = np.exp(1j * (tau @ kc))           # e^{ik.tau_mu}
    return (ph.conj()[:, None] * Hk) * ph[None, :]


def lcao_matrices(calc, kpts_scaled, txt='/dev/null', spin_index=0):
    """H(k), S(k) (lattice gauge, eV) from GPAW at arbitrary scaled k.
    spin_index selects the spin channel of a spin-polarized calculation."""
    from gpaw.lcao.tools import get_lcao_hamiltonian
    import gc
    c2 = calc.fixed_density(kpts=np.asarray(kpts_scaled), symmetry='off',
                            txt=txt)
    H_skMM, S_kMM = get_lcao_hamiltonian(c2)
    H = H_skMM[spin_index].copy()
    S = S_kMM.copy()
    del c2, H_skMM, S_kMM
    gc.collect()
    return H, S


def kgrid(n1, n2):
    return np.array([[i / n1, j / n2, 0.0] for i in range(n1)
                     for j in range(n2)])


def exact_k_data(calc, kpts_scaled, delta=1e-3, shift=0.0, spin_index=0):
    """Atom-gauge H, S and their Cartesian x, y derivatives at each k.

    delta: finite-difference step in 1/Angstrom. shift: energy subtracted
    (e.g. the vacuum level) so that H is referenced like the stored data.
    """
    cell = calc.atoms.cell.array
    B = 2 * np.pi * np.linalg.inv(cell).T          # rows: reciprocal vectors
    to_scaled = np.linalg.inv(B)                     # cart -> scaled (row form)
    tau = orbital_sites(calc)
    kc = np.asarray(kpts_scaled) @ B
    disp = np.array([[delta, 0, 0], [-delta, 0, 0],
                     [0, delta, 0], [0, -delta, 0]])
    allk = [kc]
    for d in disp:
        allk.append(kc + d)
    allk = np.concatenate(allk)
    H, S = lcao_matrices(calc, allk @ to_scaled, spin_index=spin_index)
    nk = len(kc)
    out = []
    for ik in range(nk):
        def get(idx):
            Hk = atom_gauge(H[idx] - shift * S[idx], allk[idx], tau)
            Sk = atom_gauge(S[idx], allk[idx], tau)
            return Hk, Sk
        H0, S0 = get(ik)
        Hxp, Sxp = get(nk + ik)
        Hxm, Sxm = get(2 * nk + ik)
        Hyp, Syp = get(3 * nk + ik)
        Hym, Sym = get(4 * nk + ik)
        dH = [(Hxp - Hxm) / (2 * delta), (Hyp - Hym) / (2 * delta)]
        dS = [(Sxp - Sxm) / (2 * delta), (Syp - Sym) / (2 * delta)]
        out.append(dict(k=kc[ik], H=H0, S=S0, dH=dH, dS=dS))
    return out


def solve(H, S, thresh=None):
    H = 0.5 * (H + H.conj().T)
    S = 0.5 * (S + S.conj().T)
    if thresh is None:
        return eigh(H, S)
    s, U = eigh(S)
    keep = s > thresh
    X = U[:, keep] / np.sqrt(s[keep])
    w, V = eigh(X.conj().T @ H @ X)
    return w, X @ V


def sigma(kdata, area, omega, mu, T=300.0, eta=0.08, thresh=None,
          spin=2.0, wk=None):
    """In-plane averaged sheet conductivity in units of e^2/(4 hbar)."""
    omega = np.asarray(omega, float)
    sig = np.zeros_like(omega)
    nk = len(kdata)
    wk = np.ones(nk) / nk if wk is None else np.asarray(wk)
    eigs = []
    for w_k, kd in zip(wk, kdata):
        e, c = solve(kd['H'], kd['S'], thresh)
        eigs.append(e)
        f = 1.0 / (1.0 + np.exp(np.clip((e - mu) / (KB * T), -60, 60)))
        dE = e[None, :] - e[:, None]
        df = f[:, None] - f[None, :]
        Emat = 0.5 * (e[:, None] + e[None, :])
        A2 = 0.0
        for dH, dS in zip(kd['dH'], kd['dS']):
            M = c.conj().T @ dH @ c - Emat * (c.conj().T @ dS @ c)
            A2 = A2 + 0.5 * np.abs(M) ** 2          # average of xx and yy
        sel = (dE > 1e-3) & (np.abs(df) > 1e-12)
        dEs, wgt = dE[sel], (df * A2)[sel] / dE[sel]
        for iw, hw in enumerate(omega):
            g = np.exp(-0.5 * ((dEs - hw) / eta) ** 2) / (eta * np.sqrt(2 * np.pi))
            sig[iw] += w_k * np.sum(wgt * g)
    sig *= spin * 4.0 * np.pi / area
    return sig, eigs


def sigma_streaming(calc, kpts_scaled, area, omega, mu, shift=0.0, T=300.0,
                    eta=0.08, thresholds=(None, 1e-3), spin=2.0, chunk=None,
                    delta=1e-3, spin_index=0):
    """Conductivity for several overlap-projection thresholds at once,
    processing k-points in chunks so that memory stays bounded.
    Returns ({threshold: sigma}, eigenvalues for the first threshold)."""
    kpts_scaled = np.asarray(kpts_scaled)
    nk = len(kpts_scaled)
    if chunk is None:
        chunk = 1 if calc.wfs.setups.nao > 900 else 2
    sig = {t: np.zeros_like(np.asarray(omega, float)) for t in thresholds}
    eigs = []
    for i0 in range(0, nk, chunk):
        kd = exact_k_data(calc, kpts_scaled[i0:i0 + chunk], delta=delta,
                          shift=shift, spin_index=spin_index)
        for j, t in enumerate(thresholds):
            s_, e_ = sigma(kd, area, omega, mu, T=T, eta=eta, thresh=t,
                           spin=spin, wk=np.ones(len(kd)) / nk)
            sig[t] += s_
            if j == 0:
                eigs.extend(e_)
        del kd
        __import__('gc').collect()
    return sig, eigs

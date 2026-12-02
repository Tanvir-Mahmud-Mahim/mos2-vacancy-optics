"""Transition densities on a real-space grid, for the exchange term of the BSE.

The exchange term of the Bethe-Salpeter equation is the bare Coulomb
interaction between the transition densities rho_t(r) = psi_c(r)* psi_v(r).
For localized vacancy states it is dominated by short distances, where
charges on atoms (bse.py, exchange=True) are a rough approximation. This
script rebuilds the active states stored by bse_collect.py as wave functions
on the real-space grid of GPAW, forms rho_t(r) for every transition in the
active window, and stores its Fourier components rho_t(G) for |G| < GCUT.
The smooth (pseudo) wave functions are taken on the grid, and the PAW
corrections inside the atomic spheres are added to rho_t(G) with the
atom-centered pair-density corrections of GPAW (gpaw.response.paw), so that
rho_t(G) is that of the all-electron wave functions.

Usage: python exchange_collect.py NAME POSITIONS_NPZ RUNDIR [WIN GCUT [WC SV SC]]

NAME.pkl in RUNDIR (from bse_collect.py) gives the structure, the k-points
and the states. POSITIONS_NPZ gives the atomic positions used there ('-' for
the unrelaxed structure). WIN (default 0.5 eV) is the energy window of the
active states around the band edges, GCUT (default 4.0 1/Angstrom) the
plane-wave cutoff of rho_t(G). With WC, SV and SC, the window is WIN below
the valence-band maximum and WC above the conduction-band minimum, and only
the transitions used by bse_analysis.py are kept: those that involve a
vacancy state, and the others only within SV below and SC above the band
edges. Writes RUNDIR/NAME_x.pkl.
"""
import os, sys, pickle, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from mos2hamop.structures import make_structure
from mos2hamop import optics_exact as OX
from mos2hamop import bse

BOHR = 0.529177210903


def main():
    name, npz, run = sys.argv[1:4]
    win = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    gcut = float(sys.argv[5]) if len(sys.argv) > 5 else 4.0
    wc, sv, sc_ = (float(x) for x in sys.argv[6:9]) if len(sys.argv) > 8 else (win, win, win)
    from gpaw import GPAW, FermiDirac
    from gpaw.lcao.tools import get_lcao_hamiltonian
    d = pickle.load(open(os.path.join(run, name + '.pkl'), 'rb'))
    nx = d['nx']
    atoms, _ = make_structure(nx, nx, sites=list(d['removed']))
    if npz != '-':
        atoms.positions = np.load(npz)['positions']
    t0 = time.time()
    calc = GPAW(mode='lcao', basis='dzp', xc='PBE', h=0.24,
                kpts={'size': (d['kscf'], d['kscf'], 1), 'gamma': True},
                occupations=FermiDirac(0.01), symmetry='off', txt=os.path.join(run, name + '_x.txt'))
    atoms.calc = calc
    atoms.get_potential_energy()
    v = calc.get_electrostatic_potential().mean(axis=(0, 1))
    v_vac = 0.5 * (v[2] + v[-3])
    shift = v_vac - d['v_vac']          # align with the energies stored by bse_collect
    dd = bse.restrict(d['data'], d['edges'], win, wc)
    sys.path.insert(0, os.path.dirname(__file__))
    import bse_analysis as BA
    loc = BA.localization(dict(d, data=dd), list(d['removed']), nx) if d['removed'] else [np.zeros(len(x['e'])) for x in dd]
    sel = BA.selection(dd, loc, d['edges'], sv, sc_)
    use = [ik for ik, dk in enumerate(dd) if dk['occ'].any() and (~dk['occ']).any()]
    tau = OX.orbital_sites(calc)
    cell = calc.atoms.cell.array
    B = 2 * np.pi * np.linalg.inv(cell).T
    gd = calc.wfs.gd
    # plane waves of the grid (1/Angstrom) and those kept
    # the wave-function arrays cover the cell in-plane and n_z points along z (no boundary
    # point in the non-periodic direction); the Fourier transform uses this box
    n = gd.n_c
    hz = abs(cell[2, 2]) / gd.N_c[2]
    idx = [np.fft.fftfreq(m, 1.0 / m) for m in n]
    I = np.array(np.meshgrid(*idx, indexing='ij')).reshape(3, -1).T
    Gv = I[:, :1] * B[0] + I[:, 1:2] * B[1]
    Gv[:, 2] = I[:, 2] * 2 * np.pi / (n[2] * hz)
    boxvol = abs(np.linalg.det(cell[:2, :2])) * n[2] * hz
    keep = np.linalg.norm(Gv, axis=1) < gcut
    keep &= np.linalg.norm(Gv, axis=1) > 1e-8           # G = 0 is not part of the exchange term
    dv = gd.dv                       # Bohr^3: GPAW wave functions are normalized in Bohr units
    from gpaw.response.paw import calculate_pair_density_correction
    from gpaw.response.groundstate import ResponsePAWDataset
    setups = calc.wfs.setups
    Gb = Gv[keep] * BOHR             # 1/Bohr
    Q_sGii = {}
    for a, st in enumerate(setups):
        if id(st) not in Q_sGii:
            Q_sGii[id(st)] = calculate_pair_density_correction(Gb, pawdata=ResponsePAWDataset(st)).astype(np.complex64)
    # positions relative to the first grid point (one spacing above the cell bottom along z)
    pos = calc.spos_ac @ cell
    pos[:, 2] -= hz
    phase_aG = np.exp(-1j * (pos @ Gv[keep].T)).astype(np.complex64)
    vol = boxvol
    rho, checks = {}, []
    chunk = 4 if calc.wfs.setups.nao > 300 else 50       # k-points per non-self-consistent run (memory)
    for i0 in range(0, len(use), chunk):
        part = use[i0:i0 + chunk]
        kscaled = np.array([d['data'][ik]['k'] for ik in part])
        c2 = calc.fixed_density(kpts=kscaled, symmetry='off', txt=os.path.join(run, name + '_x_nscf.txt'))
        H_kMM, S_kMM = get_lcao_hamiltonian(c2)
        H_kMM = H_kMM[0]
        wfs = c2.wfs
        for q, ik in enumerate(part):
            dk = dd[ik]
            kc = kscaled[q] @ B
            ph = np.exp(1j * (tau @ kc))
            S_lat = S_kMM[q]
            S_atom = (ph.conj()[:, None] * S_lat) * ph[None, :]
            c_atom = np.linalg.solve(bse.lowdin_half(S_atom), dk['d'])        # (nao, nstates)
            c_lat = ph[:, None] * c_atom
            # check that these are eigenvectors of GPAW's H(k) with the stored energies
            res = np.abs(H_kMM[q] @ c_lat - S_lat @ c_lat * (dk['e'] + shift)[None, :]).max()
            # GPAW builds psi_n(r) = sum_M C_nM Phi_M(r); the convention (C = c^T or its complex
            # conjugate) is fixed by requiring the grid wave functions to be orthogonal
            best = None
            for conj in (False, True):
                C_nM = np.ascontiguousarray(c_lat.T.conj() if conj else c_lat.T)
                psi = gd.zeros(len(dk['e']), dtype=complex)
                wfs.basis_functions.lcao_to_grid(C_nM, psi, q)
                ov = np.einsum('nxyz,mxyz->nm', psi.conj(), psi) * dv
                off = np.abs(ov - np.diag(np.diag(ov))).max()
                if best is None or off < best[0]:
                    best = (off, conj, psi, np.diag(ov).real)
                del psi
            off, conj, psi, norm = best
            C_nM = np.ascontiguousarray(c_lat.T.conj() if conj else c_lat.T)
            # projections <p_i|psi_n> = sum_M C_nM <p_i|Phi_M>  (GPAW LCAO wave functions of k-point q)
            P_aMi = wfs.ibzwfs._wfs_u[q].P_aMi
            P_ani = [C_nM @ np.asarray(P_aMi[a]) for a in range(len(setups))]
            norm_ae = norm + np.array([sum((P[n].conj() @ setups[a].dO_ii @ P[n]).real
                                           for a, P in enumerate(P_ani)) for n in range(len(norm))])
            checks.append(dict(k=ik, res=float(res), conj=bool(conj), norm_pseudo_min=float(norm.min()),
                               norm_ae_min=float(norm_ae.min()), norm_ae_max=float(norm_ae.max()), offdiag=float(off)))
            iv, ic = np.nonzero(dk['occ'])[0], np.nonzero(~dk['occ'])[0]
            pa, pb = np.nonzero(sel[ik])                                 # selected (v, c) pairs
            R = np.zeros((len(pa), keep.sum()), np.complex64)
            for a in np.unique(pa):
                cs = pb[pa == a]
                prod = psi[ic[cs]].conj() * psi[iv[a]][None]             # (n_c, grid)
                F = np.fft.fftn(prod, axes=(1, 2, 3)).reshape(len(cs), -1) * dv
                R[pa == a] = F[:, keep]
            # PAW corrections: sum_a e^{-iG.R_a} sum_ii' conj(P_ci) P_vi' Q_a,ii'(G)
            for at in range(len(setups)):
                Pc, Pv = P_ani[at][ic[pb]], P_ani[at][iv[pa]]
                ni = Pc.shape[1]
                X = (Pv[:, None, :] * Pc.conj()[:, :, None]).reshape(len(pa), ni * ni)
                Q = Q_sGii[id(setups[at])].reshape(-1, ni * ni)
                R += (X.astype(np.complex64) @ Q.T) * phase_aG[at][None, :]
            R = (np.stack([dk['idx'][iv[pa]], dk['idx'][ic[pb]]], axis=1), R)
            rho[ik] = R
            del psi, best
            print(name, 'k', ik, checks[-1], flush=True)
        del c2, wfs, H_kMM, S_kMM
        import gc
        gc.collect()
    out = dict(name=name, win=win, gcut=gcut, G=Gv[keep], vol=vol, cell=cell, rho=rho, checks=checks,
               idx={ik: dd[ik]['idx'] for ik in use}, t=time.time() - t0)
    pickle.dump(out, open(os.path.join(run, name + '_x.pkl'), 'wb'))
    print(name, 'done', round(time.time() - t0), 's')


if __name__ == '__main__':
    main()

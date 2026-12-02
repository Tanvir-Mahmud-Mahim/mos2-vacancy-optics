"""Corrections of the vacancy levels from HSE06, relative to the band edges.

Reads the files written by hse_levels.py (directory, default data/hse):
the pristine primitive cell (prim_rel_hse.json) and the relaxed vacancy
structures. For every structure it finds the vacancy states (states with a
weight on the Mo atoms next to the vacancies within 80% of the largest one;
for files without these
weights, the occupied state above the valence band and the empty states in
the gap) and computes

    D_occ = <E_HSE - E_PBE> (occupied vacancy states) - (E_HSE - E_PBE) at the VBM,
    D_emp = <E_HSE - E_PBE> (empty vacancy states)    - (E_HSE - E_PBE) at the CBM,

with the band edges taken at K in the primitive cell and all energies
measured from the vacuum level. D_occ < 0 means that HSE06 moves the
occupied vacancy level further down relative to the valence band than PBE.
Writes data/hse_levels.json.
"""
import os, sys, json
import numpy as np

D = os.path.join(os.path.dirname(__file__), '..', 'data')
RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(D, 'hse')
NAMES = {'single_relaxed': 'single_rel', 'pair_vert_relaxed': 'vert_rel', 'pair_s1_relaxed': 'pair1_rel'}


def main():
    p = json.load(open(os.path.join(RUN, 'prim_rel_hse.json')))
    k = np.array(p['ibz_kpts'])
    iK = int(np.argmin(np.linalg.norm(k[:, :2] - [1 / 3, 1 / 3], axis=1)))
    nv = p['nocc'] - p['bands'][0] - 1          # index of the top valence band
    ep, eh = np.array(p['e_pbe']), np.array(p['e_hse'])
    edges = dict(vbm_pbe=ep[iK, nv], cbm_pbe=ep[iK, nv + 1], vbm_hse=eh[iK, nv], cbm_hse=eh[iK, nv + 1])
    dV, dC = edges['vbm_hse'] - edges['vbm_pbe'], edges['cbm_hse'] - edges['cbm_pbe']
    out = dict(prim=dict(K=k[iK].tolist(), gap_pbe=edges['cbm_pbe'] - edges['vbm_pbe'],
                         gap_hse=edges['cbm_hse'] - edges['vbm_hse'], shift_vbm=dV, shift_cbm=dC,
                         **{a: float(b) for a, b in edges.items()}), defects={})
    print('primitive cell: gap PBE %.3f HSE06 %.3f, VBM shift %+.3f, CBM shift %+.3f'
          % (out['prim']['gap_pbe'], out['prim']['gap_hse'], dV, dC))
    for f, name in NAMES.items():
        fn = os.path.join(RUN, f + '_hse.json')
        if not os.path.exists(fn):
            continue
        d = json.load(open(fn))
        ep, eh = np.array(d['e_pbe']), np.array(d['e_hse'])
        nocc_i = d['nocc'] - d['bands'][0]          # states 0..nocc_i-1 are occupied
        occ = np.arange(ep.shape[1]) < nocc_i
        if 'loc' in d and len(d['mo_near']):
            L = np.array(d['loc'])
            lo, le = L[:, occ].max(), L[:, ~occ].max()
            mo = (L > 0.8 * lo) & occ[None, :]
            me = (L > 0.8 * le) & ~occ[None, :]
        else:
            mo = np.zeros_like(ep, bool); mo[:, nocc_i - 1] = True
            me = (ep < edges['cbm_pbe'] - 0.05) & ~occ[None, :]
        sh = eh - ep
        Docc = float(sh[mo].mean() - dV)
        Demp = float(sh[me].mean() - dC)
        rec = dict(D_occ=Docc, D_emp=Demp, n_occ_states=int(mo.sum()), n_emp_states=int(me.sum()),
                   occ_level_pbe=float(ep[mo].mean() - edges['vbm_pbe']),
                   occ_level_hse=float(eh[mo].mean() - edges['vbm_hse']),
                   emp_level_pbe=float(ep[me].mean() - edges['vbm_pbe']),
                   emp_level_hse=float(eh[me].mean() - edges['vbm_hse']),
                   emp_below_cbm_pbe=float(edges['cbm_pbe'] - ep[me].mean()),
                   emp_below_cbm_hse=float(edges['cbm_hse'] - eh[me].mean()),
                   dd_gap_pbe=float(ep[me].mean() - ep[mo].mean()), dd_gap_hse=float(eh[me].mean() - eh[mo].mean()))
        out['defects'][name] = rec
        print(name, {a: round(b, 3) if isinstance(b, float) else b for a, b in rec.items()})
    json.dump(out, open(os.path.join(D, 'hse_levels.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()

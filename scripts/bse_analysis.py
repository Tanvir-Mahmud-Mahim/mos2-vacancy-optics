"""Model Bethe-Salpeter results for the pristine layer and the vacancy structures.

Reads the files written by bse_collect.py (run directory, default run/BSE) and,
for each environment, solves the BSE with and without the electron-hole
interaction (same scissor). For hBN encapsulation the parameters are those
measured for hBN/MoS2/hBN by Goryca et al. (Nat. Commun. 10, 4172 (2019)):
eps = 4.45, r0 = 2 pi chi2d = 34 Angstrom, and the quasiparticle gap 2.160 eV,
which fixes the scissor (2.160 eV minus the PBE gap at K of the host). The
free-standing case uses eps = 1, chi2d = 6.6 Angstrom (Berkelbach et al.,
Phys. Rev. B 88, 045318 (2013)) and the GW gap of 2.7 eV of the free-standing
layer (Naik and Jain, Phys. Rev. Mater. 2, 084002 (2018)).

For each defect structure it reports the absorption per vacancy kappa in the
window 0.15 eV to (onset - 0.2 eV), where the onset is the A exciton of the
pristine layer (with interaction) or the quasiparticle gap (without), after
subtracting the conductivity of the pristine layer; the lowest bright
excitons with their energy below the A exciton; and the share of each
exciton in transitions that involve vacancy states.
Writes data/bse_results.json and data/bse_spectra.npz.
"""
import os, sys, json, pickle, glob
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from mos2hamop import bse
from mos2hamop.structures import make_structure, supercell

D = os.path.join(os.path.dirname(__file__), '..', 'data')
RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', '..', 'run', 'BSEW')
OMEGA = np.linspace(0.05, 3.0, 591)
ETA = 0.04
# Active space. Transitions that involve a vacancy state are kept from WIN_V below the
# valence-band maximum to WIN_C above the conduction-band minimum (the bound hole of a
# vacancy exciton needs valence states over a wide energy range); the other
# (band-to-band) transitions within SMALL_V and SMALL_C of the band edges. The pristine
# layer uses the band-to-band window. See bse_convergence.py for the convergence.
WIN_V, WIN_C = 1.2, 0.6
SMALL_V, SMALL_C = 0.8, 0.4
GAP = {'hBN': 2.160,   # hBN/MoS2/hBN quasiparticle gap, Goryca et al. 2019
       'free': 2.7}    # free-standing GW gap, Naik and Jain 2018
ENV = {'hBN': dict(eps=4.45, chi2d=34.0 / (2 * np.pi)),
       'free': dict(eps=1.0, chi2d=6.6)}
# Versions of the model. 'full' (screened attraction, exchange term from the
# transition densities on the real-space grid, HSE06 corrections of the vacancy
# levels) is the final model of the paper; 'direct' leaves out the exchange
# term, 'full_pbe' the HSE06 corrections, and 'atoms' computes the exchange term
# from charges on the atoms instead (for comparison).
MODELS = {'full': dict(exchange='grid', hse=True, envs=('hBN', 'free'), structs=None),
          'direct': dict(exchange=False, hse=True, envs=('hBN',), structs=None),
          'full_pbe': dict(exchange='grid', hse=False, envs=('hBN',), structs=('single_rel',)),
          'atoms': dict(exchange=True, hse=True, envs=('hBN',), structs=('single_rel',))}
STRUCT = {  # name: (pristine reference file, host)
    'single_rel': 'prim_rel_k30', 'vert_rel': 'prim_rel_k30', 'pair1_rel': 'prim_rel_k30',
    'single': 'prim_k30', 'vert': 'prim_k30'}


def direct_gap_K(d):
    """Smallest direct gap over the k-points of a pristine run (PBE)."""
    g = []
    for dk in d['data']:
        e, o = dk['e'], dk['occ']
        if o.any() and (~o).any():
            g.append(e[~o].min() - e[o].max())
    return float(min(g))


def localization(d, sites, nx):
    """Weight of every active state on the Mo atoms bonded to the removed S atoms."""
    atoms, _ = make_structure(nx, nx, sites=sites)
    ref = supercell(nx, nx).positions[sorted(sites)]
    cell = atoms.cell.array
    near = []
    for a in range(len(atoms)):
        if atoms.numbers[a] != 42:
            continue
        dm = min(np.linalg.norm(atoms.positions[a] + i * cell[0] + j * cell[1] - p)
                 for p in ref for i in (-1, 0, 1) for j in (-1, 0, 1))
        if dm < 2.8:
            near.append(a)
    mask = np.isin(d['orb_atom'], near)
    return [np.sum(np.abs(dk['d'][mask]) ** 2, axis=0) for dk in d['data']]


def selection(dd, loc, edges, sv, sc):
    """Transitions kept in the Bethe-Salpeter calculation, one boolean matrix
    (n_occ, n_empty) per k-point: every transition that involves a vacancy state
    (weight above 0.25 on the Mo atoms next to the vacancies), and the other
    transitions only between sv below the valence-band maximum and sc above the
    conduction-band minimum."""
    vbm, cbm = edges
    out = []
    for dk, l in zip(dd, loc):
        o, e = dk['occ'], dk['e']
        lv, lc = l[o] > 0.25, l[~o] > 0.25
        out.append(((e[o] > vbm - sv)[:, None] & (e[~o] < cbm + sc)[None, :]) | lv[:, None] | lc[None, :])
    return out


def level_shifts(dd, loc, corr):
    """Extra quasiparticle shift of every active state: D_occ (occupied) or
    D_emp (empty) times the weight of the state on the Mo atoms next to the
    vacancies, relative to that of the most localized state of its kind."""
    if corr is None:
        return None
    ro = max(l[dk['occ']].max() for l, dk in zip(loc, dd) if dk['occ'].any())
    re = max(l[~dk['occ']].max() for l, dk in zip(loc, dd) if (~dk['occ']).any())
    out = []
    for l, dk in zip(loc, dd):
        f = np.where(dk['occ'], np.clip(l / ro, 0, 1) * corr['D_occ'], np.clip(l / re, 0, 1) * corr['D_emp'])
        out.append(f)
    return out


def window_integral(om, s, hi):
    m = (om > 0.15) & (om < hi)
    return float(np.trapezoid(s[m], om[m]))


def compute(model):
    ex = MODELS[model]['exchange']
    hse = json.load(open(os.path.join(D, 'hse_levels.json')))['defects'] if MODELS[model]['hse'] else {}
    M = MODELS[model]
    envs = {e: ENV[e] for e in M['envs']}
    out = {'parameters': dict(eta=ETA, gap=GAP, env=ENV, window=dict(vacancy=[WIN_V, WIN_C], band=[SMALL_V, SMALL_C]),
                              model=model), 'pristine': {}, 'defects': {}}
    spectra = {'omega': OMEGA}
    load = lambda n: pickle.load(open(os.path.join(RUN, n + '.pkl'), 'rb'))

    def xg(n, d):
        if ex != 'grid':
            return None
        return bse.load_xgrid(os.path.join(RUN, n + '_x.pkl'), d['data'])
    prist = {}
    for pname in sorted(set(STRUCT.values())):
        if not os.path.exists(os.path.join(RUN, pname + '.pkl')):
            continue
        if ex == 'grid' and not os.path.exists(os.path.join(RUN, pname + '_x.pkl')):
            continue
        d = load(pname)
        X = xg(pname, d)
        gK = direct_gap_K(d)
        dd = bse.restrict(d['data'], d['edges'], SMALL_V, SMALL_C)
        prist[pname] = {}
        for env, p in envs.items():
            sc = GAP[env] - gK
            r = bse.solve_bse(dd, d['orb_atom'], d['tau'], d['cell'], scissor=sc, exchange=ex, xgrid=X, **p)
            s, st = bse.bse_sigma(r, OMEGA, eta=ETA)
            r0 = bse.solve_bse(dd, d['orb_atom'], d['tau'], d['cell'], scissor=sc, kernel=False)
            s0, _ = bse.bse_sigma(r0, OMEGA, eta=ETA)
            bright = np.nonzero(st > 0.05 * st.max())[0]
            EA = float(r['w'][bright[0]])
            prist[pname][env] = dict(EA=EA, sigma=s, sigma_ip=s0, gap_qp=float(r0['w'].min()))
            out['pristine'][f'{pname}/{env}'] = dict(gap_K_pbe=gK, scissor=sc, A_exciton=EA,
                                                     binding=float(r0['w'].min() - EA))
            spectra[f'{pname}/{env}'] = s
            spectra[f'{pname}/{env}/ip'] = s0
            print(pname, env, 'gapK', round(gK, 3), 'scissor', round(sc, 3), 'A', round(EA, 3),
                  'binding', round(r0['w'].min() - EA, 3))
    for name, pname in STRUCT.items():
        if M['structs'] is not None and name not in M['structs']:
            continue
        f = os.path.join(RUN, name + '.pkl')
        if not os.path.exists(f) or pname not in prist:
            continue
        if ex == 'grid' and not os.path.exists(os.path.join(RUN, name + '_x.pkl')):
            continue
        d = load(name)
        X = xg(name, d)
        sites = list(d['removed'])
        nv = len(sites)
        area = abs(np.linalg.det(d['cell'][:2, :2]))
        dd = bse.restrict(d['data'], d['edges'], WIN_V, WIN_C)
        loc = localization(dict(d, data=dd), sites, d['nx'])
        sel = selection(dd, loc, d['edges'], SMALL_V, SMALL_C)
        ntr = sum(int(x.sum()) for x in sel)
        dt = np.complex64 if ntr > 7000 else complex
        if MODELS[model]['hse'] and name not in hse:
            continue
        shift = level_shifts(dd, loc, hse.get(name))
        res = {}
        for env, p in envs.items():
            P = prist[pname][env]
            sc = out['pristine'][f'{pname}/{env}']['scissor']
            emax = P['EA'] + 0.4
            r = bse.solve_bse(dd, d['orb_atom'], d['tau'], d['cell'], scissor=sc, emax=emax, exchange=ex,
                              shift=shift, xgrid=X, select=sel, dtype=dt, **p)
            s, st = bse.bse_sigma(r, OMEGA, eta=ETA)
            r0 = bse.solve_bse(dd, d['orb_atom'], d['tau'], d['cell'], scissor=sc, kernel=False, emax=emax,
                               shift=shift, select=sel)
            s0, st0 = bse.bse_sigma(r0, OMEGA, eta=ETA)
            hi_b, hi_i = P['EA'] - 0.2, P['gap_qp'] - 0.2
            k_bse = window_integral(OMEGA, s - P['sigma'], hi_b) * area / nv
            k_ip = window_integral(OMEGA, s0 - P['sigma_ip'], hi_i) * area / nv
            k_bse_raw = window_integral(OMEGA, s, hi_b) * area / nv
            cuts = {f'{c}': dict(bse=window_integral(OMEGA, s - P['sigma'], P['EA'] - c) * area / nv,
                                 ip=window_integral(OMEGA, s0 - P['sigma_ip'], P['gap_qp'] - c) * area / nv)
                    for c in (0.1, 0.2, 0.3)}
            # defect character of each exciton: weight of transitions with a localized state
            tr = r['trans']
            wv = np.array([loc[t[0]][t[1]] for t in tr]); wc = np.array([loc[t[0]][t[2]] for t in tr])
            lv, lc = wv > 0.25, wc > 0.25
            amp2 = np.abs(r['A']) ** 2
            share = amp2.T @ (lv | lc).astype(float)
            share_dd = amp2.T @ (lv & lc).astype(float)       # occupied and empty vacancy states
            share_vd = amp2.T @ (~lv & lc).astype(float)      # band to empty vacancy state
            low = []
            for i in np.argsort(r['w']):
                if r['w'][i] > P['EA'] + 0.05:
                    break
                if st[i] > 0.02 * st.max():
                    low.append(dict(E=float(r['w'][i]), below_A=float(P['EA'] - r['w'][i]),
                                    strength=float(st[i]), defect_share=float(share[i]),
                                    dd_share=float(share_dd[i]), vd_share=float(share_vd[i])))
            # lowest independent-particle transition between vacancy states (with scissor)
            de_t = r['de'] + r['dq'] + sc
            e_dd = float(de_t[lv & lc].min()) if (lv & lc).any() else None
            # strongest exciton below the A exciton made of transitions between vacancy states
            cand = [i for i in range(len(r['w'])) if r['w'][i] < P['EA'] - 0.05 and share_dd[i] > 0.8]
            strongest = None
            if cand:
                i = max(cand, key=lambda j: st[j])
                e_mean = float(amp2[:, i] @ de_t)          # weighted transition energy without attraction
                strongest = dict(E=float(r['w'][i]), below_A=float(P['EA'] - r['w'][i]), strength=float(st[i]),
                                 ip_energy=e_mean, binding=e_mean - float(r['w'][i]))
            # strongest peak of the vacancy spectrum below the A exciton
            m = OMEGA < P['EA'] - 0.1
            dsp = (s - P['sigma'])[m]
            peak = dict(E=float(OMEGA[m][np.argmax(dsp)]), below_A=float(P['EA'] - OMEGA[m][np.argmax(dsp)]),
                        height=float(dsp.max() * area / nv))
            # where the vacancy absorption begins (first exceeds 20% of its largest value) and
            # its centroid, below the edge at 0.13 eV under the A exciton
            mb = OMEGA < P['EA'] - 0.13
            yb = (s - P['sigma'])[mb]
            onset = float(OMEGA[mb][np.nonzero(yb > 0.2 * yb.max())[0][0]])
            ypos = np.clip(yb, 0, None)
            centroid = float(np.sum(OMEGA[mb] * ypos) / np.sum(ypos))
            peak.update(onset=onset, onset_below_A=float(P['EA'] - onset), centroid=centroid,
                        centroid_below_A=float(P['EA'] - centroid))
            m0 = OMEGA < P['gap_qp'] - 0.1
            dsp0 = (s0 - P['sigma_ip'])[m0]
            peak_ip = dict(E=float(OMEGA[m0][np.argmax(dsp0)]), height=float(dsp0.max() * area / nv))
            res[env] = dict(peak=peak, peak_ip=peak_ip, strongest_dd=strongest, window_cuts=cuts, lowest_dd_transition=e_dd, kappa_bse=k_bse, kappa_ip_scissor=k_ip, kappa_bse_no_subtraction=k_bse_raw,
                            window_bse=hi_b, window_ip=hi_i, bright_below_A=low[:12],
                            lowest_exciton=float(r['w'].min()), lowest_below_A=float(P['EA'] - r['w'].min()))
            spectra[f'{name}/{env}'] = s
            spectra[f'{name}/{env}/ip'] = s0
            print(name, env, f"kappa BSE {k_bse:.1f} (raw {k_bse_raw:.1f}) IP+scissor {k_ip:.1f}",
                  'lowest exciton below A', round(P['EA'] - r['w'].min(), 3),
                  'bright:', [(round(x['below_A'], 3), round(x['strength'], 2), round(x['dd_share'], 2), round(x['vd_share'], 2)) for x in low[:8]])
        out['defects'][name] = dict(nvac=nv, area=area, pristine=pname, **res)
    for env in envs:
        for a, b in (('vert_rel', 'single_rel'), ('pair1_rel', 'single_rel'), ('vert', 'single')):
            if a in out['defects'] and b in out['defects']:
                A, B = out['defects'][a][env], out['defects'][b][env]
                out.setdefault('ratios', {})[f'{a}/{b}/{env}'] = dict(
                    bse=A['kappa_bse'] / B['kappa_bse'], ip_scissor=A['kappa_ip_scissor'] / B['kappa_ip_scissor'],
                    bse_cuts={c: A['window_cuts'][c]['bse'] / B['window_cuts'][c]['bse'] for c in A['window_cuts']},
                    ip_cuts={c: A['window_cuts'][c]['ip'] / B['window_cuts'][c]['ip'] for c in A['window_cuts']})
    return out, spectra


def main():
    final, spectra = compute('full')
    final['variants'] = {}
    for model in MODELS:
        o, sp = (final, spectra) if model == 'full' else compute(model)
        final['variants'][model] = dict(
            pristine={k: v for k, v in o['pristine'].items()},
            defects={n: {env: dict(kappa_bse=v[env]['kappa_bse'], kappa_ip_scissor=v[env]['kappa_ip_scissor'],
                                   peak=v[env]['peak'], peak_ip=v[env]['peak_ip'], strongest_dd=v[env]['strongest_dd'],
                                   window_cuts=v[env]['window_cuts'], lowest_below_A=v[env]['lowest_below_A'])
                         for env in v if env in ENV} for n, v in o['defects'].items()},
            ratios=o.get('ratios', {}))
        if model != 'full':
            for k, v in sp.items():
                if k != 'omega':
                    spectra[f'{model}/{k}'] = v
    json.dump(final, open(os.path.join(D, 'bse_results.json'), 'w'), indent=1)
    np.savez_compressed(os.path.join(D, 'bse_spectra.npz'), **{k.replace('/', '__'): v for k, v in spectra.items()})
    print(json.dumps(final.get('ratios', {}), indent=1))


if __name__ == '__main__':
    main()

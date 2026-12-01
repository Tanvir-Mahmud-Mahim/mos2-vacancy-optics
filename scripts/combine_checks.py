"""Collect the tests of the approximations into data/checks.json.

Inputs: data/exact/check/*.npz (denser optics mesh and relaxed structures),
data/exact/prim.npz and data/exact/check/prim_relaxed.npz (host gaps),
data/exact/arr/single.npz and single_relaxed.npz, data/soc_levels.json,
data/eta_spin_checks.json, data/window_sensitivity.json.
Each structure is integrated with the window of its own host: the gap of
the unrelaxed primitive cell for unrelaxed structures and the gap of the
relaxed primitive cell for relaxed structures.
"""
import os, json
import numpy as np

D = os.path.join(os.path.dirname(__file__), '..', 'data')
E = os.path.join(D, 'exact')


def host(f):
    d = np.load(f); e = d['eigs']; n = 13
    vbm, cbm = float(e[:, n - 1].max()), float(e[:, n].min())
    zs = np.sort(d['positions'][d['numbers'] == 16][:, 2])
    return dict(vbm=vbm, cbm=cbm, gap=cbm - vbm, ss=float(zs[-1] - zs[0]))


def kappa(f, gap):
    d = np.load(f); o = d['omega']; m = (o > 0.15) & (o < gap - 0.2)
    return float(np.trapezoid(d['sigma'][m], o[m]) * float(d['area']) / max(len(d['removed']), 1))


def levels(f, h):
    d = np.load(f); e = d['eigs'][0]
    return [float(x - h['vbm']) for x in e if h['vbm'] + 0.05 < x < h['cbm'] - 0.05]


def main():
    hu = host(os.path.join(E, 'prim.npz')); hr = host(os.path.join(E, 'check', 'prim_relaxed.npz'))
    out = dict(host_unrelaxed=hu, host_relaxed=hr)
    C = lambda n: os.path.join(E, 'check', n + '.npz')
    A = lambda n: os.path.join(E, 'arr', n + '.npz')
    # denser optics mesh (3x3 instead of 2x2 on the 5x5 cell); single on 3x3 from the k-mesh test
    k1 = kappa(C('single_k3'), hu['gap'])
    out['kmesh'] = {n: dict(ratio_k3=kappa(C(n + '_k3'), hu['gap']) / k1,
                            ratio_k2=kappa(A(n), hu['gap']) / kappa(A('single'), hu['gap']))
                    for n in ('pair_s1', 'pair_vert', 'tri_compact') if os.path.exists(C(n + '_k3'))}
    # relaxation: each relaxed structure with the relaxed host gap
    kr = kappa(A('single_relaxed'), hr['gap']); ku = kappa(A('single'), hu['gap'])
    rel = dict(single=dict(kappa_relaxed=kr, kappa_unrelaxed=ku, change=kr / ku - 1,
                           levels_relaxed=levels(A('single_relaxed'), hr), levels_unrelaxed=levels(A('single'), hu)))
    for n in ('pair_s1', 'pair_vert', 'tri_compact'):
        f = C(n + '_relaxed')
        if os.path.exists(f):
            rel[n] = dict(ratio_relaxed=kappa(f, hr['gap']) / kr,
                          ratio_unrelaxed=kappa(A(n), hu['gap']) / ku,
                          levels_relaxed=levels(f, hr))
    if os.path.exists(C('single_relaxed_k6')):
        rel['single']['kappa_relaxed_k6'] = kappa(C('single_relaxed_k6'), hr['gap'])
        # unrelaxed single vacancy of the size series: same 5x5 cell and 6x6 optics mesh
        rel['single']['kappa_unrelaxed_k6'] = kappa(os.path.join(E, 'v1_N5.npz'), hu['gap'])
        rel['single']['change_k6'] = rel['single']['kappa_relaxed_k6'] / rel['single']['kappa_unrelaxed_k6'] - 1
        if os.path.exists(C('pair_vert_relaxed_k6')) and 'pair_vert' in rel:
            rel['pair_vert']['ratio_relaxed_k6'] = (kappa(C('pair_vert_relaxed_k6'), hr['gap'])
                                                   / rel['single']['kappa_relaxed_k6'])
    # charged vacancy (spin polarized, charge -1) and the spin-summed validation run
    if os.path.exists(C('v1_N4_spin')):
        sp = np.load(C('v1_N4_spin')); ref = np.load(os.path.join(E, 'v1_N4.npz'))
        o = ref['omega']; m = (o > 0.15) & (o < hu['gap'] - 0.2)
        out['spin_validation'] = dict(a_sub_spin=float(np.trapezoid(sp['sigma'][m], o[m])),
                                      a_sub_ref=float(np.trapezoid(ref['sigma'][m], o[m])))
    for n in ('single_m1', 'v1_N4_spin'):
        if os.path.exists(C(n)):
            d = np.load(C(n), allow_pickle=True)
            out[n] = dict(kappa=kappa(C(n), hu['gap']), magmom=float(d['magmom']) if 'magmom' in d else None,
                          charge=int(d['charge']) if 'charge' in d else 0)
    for k in ('single_relaxed', ):
        d = np.load(A(k)); u = np.load(A('single'))
        rel['single']['max_displacement'] = float(np.linalg.norm(d['positions'] - u['positions'], axis=1).max())
    out['relaxation'] = rel
    for f in ('soc_levels.json', 'eta_spin_checks.json', 'window_sensitivity.json'):
        p = os.path.join(D, f)
        if os.path.exists(p):
            out[f[:-5]] = json.load(open(p)) if f != 'window_sensitivity.json' else json.load(open(p))['summary']
    json.dump(out, open(os.path.join(D, 'checks.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'window_sensitivity'}, indent=1)[:4000])


if __name__ == '__main__':
    main()

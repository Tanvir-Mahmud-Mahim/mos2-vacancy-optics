"""Compare the present optics with the method of the first version.

Reads the five 4x4 structures in data/exact/legacy (each run with
exact_optics_run.py --legacy, which also stores the conductivity from the
previous real-space reconstruction), the archived values of the first
version (data/dft_analysis.json), and the primitive and 4x4 pristine
spectra. Writes data/legacy_comparison.json.
"""
import os, json, glob
import numpy as np

D = os.path.join(os.path.dirname(__file__), '..', 'data')


def nocc(numbers):
    return int(round((14 * (numbers == 42).sum() + 6 * (numbers == 16).sum()) / 2))


def main():
    p = np.load(os.path.join(D, 'exact', 'prim.npz'))
    e = p['eigs']; n = nocc(p['numbers'])
    gap = float(e[:, n].min() - e[:, n - 1].max())
    an = json.load(open(os.path.join(D, 'dft_analysis.json')))
    arch = {r['name']: r for r in an['results']}
    gap_old = an['gap0']
    rows = []
    for f in sorted(glob.glob(os.path.join(D, 'exact', 'legacy', '*.npz'))):
        d = np.load(f); name = os.path.basename(f)[:-4]; o = d['omega']
        m_new = (o > 0.15) & (o < gap - 0.2)
        m_old = (o > 0.15) & (o < gap_old - 0.2)
        meta = json.loads(str(d['meta']))
        rows.append(dict(label=name.replace('_', r'\_'), name=name, nvac=len(d['removed']),
                         rattle=float(meta.get('rattle', 0.0)),
                         archived=float(arch[name]['a_sub']),
                         legacy=float(np.trapezoid(d['sigma_legacy'][m_old], o[m_old])),
                         exact=float(np.trapezoid(d['sigma'][m_new], o[m_new]))))
        print(rows[-1])
    q = np.load(os.path.join(D, 'exact', 'prist_4x4.npz'))
    dev = 100 * np.abs(q['sigma'] - p['sigma']).max() / p['sigma'].max()
    json.dump(dict(gap=gap, gap_first_version=gap_old, prim_super_dev_percent=float(dev), rows=rows),
              open(os.path.join(D, 'legacy_comparison.json'), 'w'), indent=1)
    print('gap', gap, 'prim/super max dev %', dev)


if __name__ == '__main__':
    main()

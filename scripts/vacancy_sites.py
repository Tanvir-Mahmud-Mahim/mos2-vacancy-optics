"""Explicit vacancy arrangements for the controlled pair and cluster series.

Prints JSON lists of atom indices (in the pristine NxN supercell) for:
  pair_s<k>   two top-layer vacancies in the k-th neighbour shell of the anchor
  pair_vert   top and bottom sulfur of the same column (vertical divacancy)
  tri_compact three mutually nearest top-layer vacancies
  tri_line    three top-layer vacancies on a straight nearest-neighbour line
  tri_spread  three top-layer vacancies as far apart as the cell allows
Usage: python vacancy_sites.py N
"""
import sys, json, itertools
import numpy as np
sys.path.insert(0, __import__('os').path.join(__import__('os').path.dirname(__file__), '..', 'src'))
from mos2hamop.structures import supercell, sulfur_indices


def main(N):
    at = supercell(N, N)
    cell = at.cell.array
    top = sulfur_indices(at, 'top'); bot = sulfur_indices(at, 'bottom')
    pos = at.positions
    c = 0.5 * (cell[0] + cell[1])
    anchor = min(top, key=lambda i: np.linalg.norm(pos[i][:2] - c[:2]))

    def mind(i, j):
        return min(np.linalg.norm(pos[j] + m1 * cell[0] + m2 * cell[1] - pos[i])
                   for m1 in (-1, 0, 1) for m2 in (-1, 0, 1))

    d = {j: round(mind(anchor, j), 2) for j in top if j != anchor}
    shells = sorted(set(d.values()))
    out = {'single': [anchor]}
    for k, s in enumerate(shells, 1):
        j = min(jj for jj in d if d[jj] == s)
        out[f'pair_s{k}'] = [anchor, j]
    vert = min(bot, key=lambda j: np.linalg.norm(pos[j][:2] - pos[anchor][:2]))
    out['pair_vert'] = [anchor, vert]
    nn = [j for j in d if d[j] == shells[0]]
    for a, b in itertools.combinations(nn, 2):
        if round(mind(a, b), 2) == shells[0]:
            out['tri_compact'] = [anchor, a, b]; break
    for a in nn:
        # b such that anchor is the midpoint of a and b (straight line)
        for b in nn:
            if b != a and abs(mind(a, b) - 2 * mind(anchor, a)) < 0.02:
                out['tri_line'] = [a, anchor, b]; break
        if 'tri_line' in out:
            break
    best = None
    for a, b in itertools.combinations([j for j in top if j != anchor], 2):
        m = min(mind(anchor, a), mind(anchor, b), mind(a, b))
        if best is None or m > best[0] + 1e-6:
            best = (m, [anchor, a, b])
    out['tri_spread'] = best[1]
    out['_shells'] = shells
    out['_tri_spread_min_dist'] = round(best[0], 2)
    print(json.dumps(out))


if __name__ == '__main__':
    main(int(sys.argv[1]))

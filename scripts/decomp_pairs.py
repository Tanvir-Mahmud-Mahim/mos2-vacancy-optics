"""Group the sub-gap absorption of a decomposition run by its initial and final states.

Reads a JSON file written by transition_decomp.py and sums the integrated
absorption inside the window over transitions whose final state is a defect
state, grouped by the energy of the final state (relative to the valence-band
maximum, rounded to 0.1 eV) and by whether the initial state is a defect
state. Prints the groups that carry more than 2% of A_sub.

Usage: python decomp_pairs.py DECOMP_JSON [OUT_JSON]
"""
import sys, json
import numpy as np

t = json.load(open(sys.argv[1]))
vbm, cbm = t['vbm'], t['cbm']
gap = cbm - vbm
fac = t['fac']
nk = len(t['transitions'])
WLOC, LO, HI = 0.25, -0.15, 0.3
groups = {}
tot = 0.0
for tr in t['transitions']:
    ei, ej = np.array(tr['e_i']), np.array(tr['e_j'])
    wi, wj = np.array(tr['w_i']), np.array(tr['w_j'])
    w = np.array(tr['weight'])
    dE = ej - ei
    # the Gaussian broadening moves weight across the window edges; for the
    # grouping the transition energy itself is used
    win = (dE > 0.15) & (dE < gap - 0.2)
    di = (wi > WLOC) & (ei > vbm + LO) & (ei < cbm + HI)
    dj = (wj > WLOC) & (ej > vbm + LO) & (ej < cbm + HI)
    for k in np.nonzero(win)[0]:
        key = ('D' if di[k] else 'V', round(float(ei[k] - vbm), 1) if di[k] else None,
               'D' if dj[k] else 'C', round(float(ej[k] - vbm), 1))
        groups[key] = groups.get(key, 0.0) + w[k] * fac / nk
        tot += w[k] * fac / nk
print('sum inside window (unbroadened)', round(tot, 4), ' A_sub (broadened)', round(t['a_sub_total'], 4))
rows = []
for k, v in sorted(groups.items(), key=lambda x: -x[1]):
    rows.append(dict(initial=k[0], e_initial=k[1], final=k[2], e_final=k[3], fraction=v / tot))
    if v / tot > 0.02:
        print(k, round(v / tot, 3))
if len(sys.argv) > 2:
    json.dump(dict(source=sys.argv[1], total_unbroadened=tot, groups=rows), open(sys.argv[2], 'w'), indent=1)

"""Check of the 1s exciton solver used to validate the model Bethe-Salpeter equation.

The 2D Wannier equation with the Rytova-Keldysh interaction is solved for
parameter sets published together with their 1s binding energies:
  - hBN-encapsulated MoS2, Goryca et al., Nat. Commun. 10, 4172 (2019):
    reduced mass 0.275, kappa 4.45, r0 = 3.4 nm, E_b = 221 meV (fitted to
    the measured Rydberg series);
  - hBN-encapsulated WSe2, Stier et al., Phys. Rev. Lett. 120, 057405 (2018):
    reduced mass 0.20, kappa 4.5, r0 = 4.5 nm, calculated E_b = 161 meV;
  - free-standing MoS2, Berkelbach et al., Phys. Rev. B 88, 045318 (2013):
    reduced mass 0.25, chi_2D = 6.6 A (r0 = 2 pi chi_2D), E_b = 0.54 eV.
Runs in a few seconds: python tests/test_wannier_exciton.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts'))
from exciton_wannier import binding_1s

CASES = [('MoS2 in hBN (Goryca 2019)', 0.275, 4.45, 34.0, 0.221, 0.005),
         ('WSe2 in hBN (Stier 2018)', 0.20, 4.5, 45.0, 0.161, 0.003),
         ('free-standing MoS2 (Berkelbach 2013)', 0.25, 1.0, 2 * np.pi * 6.6, 0.54, 0.02)]

ok = True
for name, mu, eps, r0, ref, tol in CASES:
    eb, _ = binding_1s(mu, eps, r0)
    good = abs(eb - ref) <= tol
    ok &= good
    print(f"{name:38s} E_b = {eb * 1e3:6.1f} meV  (published {ref * 1e3:.0f} meV)  {'OK' if good else 'FAIL'}")
print('all checks passed' if ok else 'CHECK FAILED')
sys.exit(0 if ok else 1)

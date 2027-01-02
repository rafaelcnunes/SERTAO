"""
Diagnostic plots for the SERTAO neutrinos module.

Saves nu_phase_space.png and nu_background.png in the current directory.
The numerical validation is in tests/test_physics.py.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad

from SERTAO.neutrinos import fermi_dirac_rho, get_neutrinos

# ── Phase-space integral vs direct integration ────────────────────
y = np.logspace(-4, 4, 60)


def exact(y):
    f = lambda x: x**2 * np.sqrt(x**2 + y**2) / (np.exp(x) + 1.0)
    return sum(quad(f, a, b, epsabs=0, epsrel=1e-12, limit=400)[0]
               for a, b in ((0, 1), (1, 10), (10, 80)))


ref = np.array([exact(v) for v in y])
rel, nr = fermi_dirac_rho(np.array([0.0, 1e8]))

fig, (a, b) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
a.loglog(y, fermi_dirac_rho(y), label=r"$I_\rho(y)$")
a.axhline(rel, color="k", ls=":", lw=1, label="early times (relativistic)")
a.loglog(y, nr / 1e8 * y, "k--", lw=1, label="late times (non-relativistic)")
a.set_ylim(1, None); a.legend(); a.set_ylabel(r"$I_\rho$")
b.loglog(y, np.maximum(np.abs(fermi_dirac_rho(y) / ref - 1), 1e-16), ".")
b.set_xlabel(r"$y = m_\nu a / k_B T_{\nu,0}$"); b.set_ylabel("relative error")
fig.tight_layout(); fig.savefig("nu_phase_space.png", dpi=150)

# ── Background evolution ──────────────────────────────────────────
z = np.logspace(-2, 5, 300)
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
for config, sum_m in (("single", 0.06), ("normal", 0.06), ("inverted", 0.10),
                      ("degenerate", 0.30), ("degenerate", 0.0)):
    nu = get_neutrinos(sum_m, config=config)
    label = rf"{config}, $\Sigma m_\nu={sum_m}$ eV"
    a.loglog(1 + z, nu.omega_nu(z) / (1 + z)**3, label=label)
    b.semilogx(1 + z, nu.w(z), label=label)
    print(f"{config:<11} sum={sum_m:.2f} eV  masses={np.round(nu.masses, 4)}  "
          f"omega_nu0={nu.omega_nu0:.4e}")
a.set_xlabel("1+z"); a.set_ylabel(r"$\omega_\nu(z)/(1+z)^3$"); a.legend(fontsize=8)
b.set_xlabel("1+z"); b.set_ylabel(r"$w_\nu$"); b.axhline(1 / 3, color="k", ls=":", lw=1)
fig.tight_layout(); fig.savefig("nu_background.png", dpi=150)

# ============================================================
# DESI BAO likelihoods
#   DR1 : arXiv:2404.03002
#   DR2 : arXiv:2503.14738
# ============================================================

import os
import numpy as np


class DESIBAOLikelihood:
    """
    Gaussian likelihood for the DESI BAO distances DV/rd, DM/rd and DH/rd.

    Parameters
    ----------
    release : 'DR1' or 'DR2'. DR2 contains the DR1 data: never combine them.
    data_dir : SERTAO data directory (reads BAO_DESI/<release>_{mean,cov}.txt)
    """

    RELEASES = ("DR1", "DR2")

    def __init__(self, release, data_dir="data"):
        if release not in self.RELEASES:
            raise ValueError(f"release must be one of {self.RELEASES}, got {release!r}")
        self.release = release

        base = os.path.join(data_dir, "BAO_DESI", release)
        with open(base + "_mean.txt") as f:
            rows = [l.split() for l in f if l.strip() and not l.startswith("#")]
        self.z        = np.array([float(r[0]) for r in rows])
        self.data     = np.array([float(r[1]) for r in rows])
        self.quantity = [r[2].split("_")[0] for r in rows]      # DV | DM | DH
        self._which   = [("DV", "DM", "DH").index(q) for q in self.quantity]
        self.cov      = np.loadtxt(base + "_cov.txt")

        n = len(self.data)
        if self.cov.shape != (n, n):
            raise ValueError(f"DESI {release} covariance shape {self.cov.shape} "
                             f"!= ({n}, {n})")
        self.invcov = np.linalg.inv(self.cov)

    def get_theory_vector(self, cosmo):
        DM, DH = cosmo.DM(self.z), cosmo.DH(self.z)
        dist = {"DM": DM, "DH": DH, "DV": (DM**2 * self.z * DH)**(1.0 / 3.0)}
        return (np.choose(self._which, [dist[q] for q in ("DV", "DM", "DH")])
                / cosmo.rd_sound_horizon())

    def loglkl(self, cosmo):
        """Return (logL, chi2)."""
        delta = self.get_theory_vector(cosmo) - self.data
        chi2  = float(delta @ self.invcov @ delta)
        return -0.5 * chi2, chi2

# ============================================================
# DESI DR1 Full Shape + reconstructed BAO — ShapeFit likelihood
# Reference: arXiv:2411.12022, arXiv:2106.07641, arXiv:2404.07283,
#            arXiv:2602.18761
# ============================================================
#
# Compressed data vector: (qiso, qap, df, dm) per tracer
# 6 tracers (BGS, LRG1, LRG2, LRG3+ELG1, ELG2, QSO) = 24 parameters
#
# Definitions (arXiv:2602.18761, eqs. 3.1–3.4)
# -----------------------------------------------
#
#   q_par(z) = H_fid(z) * rd_fid / (H(z) * rd)
#   q_per(z) = DM(z) * rd_fid / (DM_fid(z) * rd)
#
#   qiso(z)  = [q_par * q_per^2]^(1/3)
#            = [DV(z) / DV_fid(z)] * (rd_fid / rd)
#
#   qap(z)   = q_par / q_per
#            = [DH(z) / DM(z)] / [DH_fid(z) / DM_fid(z)]
#            (rd cancels — qap is independent of rd)
#
#   df(z)    = [f sqrt(A_p)](z) / [f sqrt(A_p)]_fid(z)
#            A_p = P_nw(k_p/s) / s^3 : no-wiggle amplitude at the pivot
#
#   dm       = m - m_fid
#            m = d ln T_nw^2 / d ln k at k_p/s (model) or k_p (fiducial)
#            T_nw = no-wiggle transfer function (Eisenstein & Hu 1998)
#            k_p  = 0.03 h_fid/Mpc                (pivot scale)
#            s    = rd / rd_fid                   (template dilation)
#
# df and dm follow arXiv:2106.07641 (eqs. 3.11, 3.14) and desilike, the code
# that produced the data. n_s is fixed to its fiducial value (dn = 0).
#
# Fiducial cosmology (DESI DR1 flat LCDM)
# -----------------------------------------
# H0=67.36, Omega_m=0.3152 (cdm + b + 0.06 eV neutrinos), Omega_b=0.04930,
# sigma8=0.8111
# Fiducial quantities (DM_fid, DH_fid, DV_fid, fs8_fid, m_fid)
# are pre-computed once at construction from GenericCosmology.
# ============================================================

import os
import numpy as np
import h5py

from SERTAO.cosmology import GenericCosmology
from SERTAO.neutrinos import SUM_M_FID, light_species


class FSDESILikelihood:
    """
    DESI DR1 Full Shape ShapeFit likelihood
    """

    # ── DESI DR1 fiducial cosmology ───────────────────────────────
    _H0_FID    = 67.36      # km/s/Mpc
    _OM_FID    = 0.3152
    _OB_FID    = 0.04930
    _S8_FID    = 0.8111     # sigma8 at z=0

    _NS_FID    = 0.9649     # primordial tilt, not varied by ShapeFit

    # ShapeFit pivot: 0.03 h_fid/Mpc, in 1/Mpc
    _KP        = 0.03 * _H0_FID / 100.0

    # Gauss-Legendre nodes in ln k [1/Mpc] for the sigma8 integral
    _LNK, _WK  = np.polynomial.legendre.leggauss(96)
    _LNK       = np.log(1e-4) + 0.5 * (_LNK + 1.0) * np.log(1e5)
    _WK        = 0.5 * np.log(1e5) * _WK

    # HDF5 file names. %2Bbao-recon: the vector is ShapeFit + reconstructed
    # BAO, so it must not be combined with BAO_DESI_DR1/DR2.
    _H5_FILES = {
        'BGS':      'likelihood_shapefit_spectrum-poles-rotated%2Bbao-recon_syst-rotation-hod-photo_BGS_BRIGHT-21.5_GCcomb_z0.1-0.4_thetacut0.05.h5',
        'LRG1':     'likelihood_shapefit_spectrum-poles-rotated%2Bbao-recon_syst-rotation-hod-photo_LRG_GCcomb_z0.4-0.6_thetacut0.05.h5',
        'LRG2':     'likelihood_shapefit_spectrum-poles-rotated%2Bbao-recon_syst-rotation-hod-photo_LRG_GCcomb_z0.6-0.8_thetacut0.05.h5',
        'LRG3ELG1': 'likelihood_shapefit_spectrum-poles-rotated%2Bbao-recon_syst-rotation-hod-photo_LRG_GCcomb_z0.8-1.1_thetacut0.05.h5',
        'ELG2':     'likelihood_shapefit_spectrum-poles-rotated%2Bbao-recon_syst-rotation-hod-photo_ELG_LOPnotqso_GCcomb_z1.1-1.6_thetacut0.05.h5',
        'QSO':      'likelihood_shapefit_spectrum-poles-rotated%2Bbao-recon_syst-rotation-hod-photo_QSO_GCcomb_z0.8-2.1_thetacut0.05.h5',
    }

    def __init__(self, data_dir='data'):
        h5_dir = os.path.join(data_dir, 'FS_DESI_DR1')

        # ── Read HDF5 files ───────────────────────────────────────
        self.tracers   = list(self._H5_FILES.keys())
        self.n_tracer  = len(self.tracers)
        self.n_per     = 4            # qiso, qap, df, dm
        self.n_data    = self.n_tracer * self.n_per   # 24

        z_effs   = []
        data_vec = []
        cov_blocks = []
        params_per_tracer = []

        for tracer in self.tracers:
            path = os.path.join(h5_dir, self._H5_FILES[tracer])
            with h5py.File(path, 'r') as h:
                sf     = h['observable/shapefit']
                z      = float(sf.attrs['zeff'])
                params = [p.decode() for p in sf['labels_values'][()]]
                data   = np.array([float(sf[p]['value'][()].flat[0])
                                   for p in params])
                cov    = h['covariance/value'][()]

            z_effs.append(z)
            data_vec.append(data)
            cov_blocks.append(cov)
            params_per_tracer.append(params)

        self.z_eff  = np.array(z_effs)
        self.data   = np.concatenate(data_vec)          # (24,)

        # Block-diagonal joint covariance (tracers are non-overlapping in z)
        self.cov = np.zeros((self.n_data, self.n_data))
        for i, blk in enumerate(cov_blocks):
            s, e = i*self.n_per, (i+1)*self.n_per
            self.cov[s:e, s:e] = blk

        self.inv_cov = np.linalg.inv(self.cov)

        # ── Pre-compute fiducial quantities ───────────────────────
        self._build_fiducial()

    # ── Fiducial cosmology (pre-computed once) ────────────────────

    def fiducial_cosmology(self):
        """DESI DR1 fiducial flat LCDM, with the same H(z) as the models."""
        H0 = self._H0_FID
        h2 = (H0 / 100.0)**2
        Om = self._OM_FID - SUM_M_FID / 93.14 / h2       # cdm + baryons

        def H(z):
            light, light0 = light_species(z, {"H0": H0})
            return H0 * np.sqrt(Om*(1+z)**3 + light + 1.0 - Om - light0)

        return GenericCosmology(H, H0=H0, Omega_m=Om, Omega_b=self._OB_FID,
                                sigma8_0=self._S8_FID)

    def _build_fiducial(self):
        """
        Fiducial distances, fsigma8, r_d and m at each z_eff. They come from
        the same code as the theory, so all ratios are 1 at the fiducial.
        """
        cosmo = self.fiducial_cosmology()
        self._RD_FID  = cosmo.rd_sound_horizon()
        self._DM_fid  = cosmo.DM(self.z_eff)
        self._DH_fid  = cosmo.DH(self.z_eff)
        self._DV_fid  = cosmo.DV(self.z_eff)
        self._m_fid, amp = self._shape(cosmo, s=1.0)
        self._f_amp_fid  = cosmo.fsigma8(self.z_eff) * amp

    # ── Shape of the no-wiggle spectrum ───────────────────────────

    @staticmethod
    def _T_nw(k, om_h2, ob_h2):
        """
        No-wiggle transfer function, Eisenstein & Hu (1998), eqs. 26 and 28-31.
        k in 1/Mpc, om_h2 = Omega_m h^2, ob_h2 = Omega_b h^2.
        """
        fb    = ob_h2 / om_h2
        sound = 44.5 * np.log(9.83 / om_h2) / np.sqrt(1.0 + 10.0 * ob_h2**0.75)  # Mpc
        alpha = 1.0 - 0.328*np.log(431.0*om_h2)*fb + 0.38*np.log(22.3*om_h2)*fb**2
        gamma = om_h2 * (alpha + (1.0 - alpha) / (1.0 + (0.43*k*sound)**4))
        q     = k * (2.7255 / 2.7)**2 / gamma
        L0    = np.log(2.0*np.e + 1.8*q)
        return L0 / (L0 + (14.2 + 731.0/(1.0 + 62.5*q)) * q**2)

    def _shape(self, cosmo, s):
        """
        Slope m = dlnT_nw^2/dlnk and amplitude sqrt(A_p)/sigma8 at k_p/s,
        with A_p = P_nw(k_p/s)/s^3 and s = rd/rd_fid.
        """
        wm, wb = cosmo.omega_m, cosmo.omega_b
        P = lambda k: k**self._NS_FID * self._T_nw(k, wm, wb)**2

        kp, dk = self._KP / s, 0.01
        lo, mid, hi = P(kp * np.exp(np.array([-dk, 0.0, dk])))
        m = np.log(hi / lo) / (2.0 * dk) - self._NS_FID

        k = np.exp(self._LNK)
        x = 8.0 * k / cosmo.h                            # R = 8 Mpc/h
        W = 3.0 * (np.sin(x) - x*np.cos(x)) / x**3
        sigma8 = np.sqrt(self._WK @ (k**3 * P(k) * W**2) / (2.0 * np.pi**2))
        return m, np.sqrt(mid / s**3) / sigma8

    # ── Theory prediction ─────────────────────────────────────────

    def get_theory_vector(self, cosmo):
        """ShapeFit theory vector: (qiso, qap, df, dm) for each tracer."""
        s  = cosmo.rd_sound_horizon() / self._RD_FID
        if not s > 0.0:                      # H(z) diverges in the early universe
            return np.full(self.n_data, np.nan)
        DM = cosmo.DM(self.z_eff)
        DH = cosmo.DH(self.z_eff)
        DV = (DM**2 * self.z_eff * DH)**(1/3)
        m, amp = self._shape(cosmo, s)

        theory = np.empty((self.n_tracer, self.n_per))
        theory[:, 0] = DV / self._DV_fid / s
        theory[:, 1] = (DH / DM) / (self._DH_fid / self._DM_fid)
        theory[:, 2] = cosmo.fsigma8(self.z_eff) * amp / self._f_amp_fid
        theory[:, 3] = m - self._m_fid
        return theory.ravel()

    # ── Log-likelihood ────────────────────────────────────────────

    def __call__(self, cosmo):
        """
        Compute the DESI DR1 FS ShapeFit log-likelihood.
        """
        theory = self.get_theory_vector(cosmo)
        delta  = theory - self.data
        chi2   = float(delta @ self.inv_cov @ delta)
        return -0.5 * chi2

    # ── Diagnostics ───────────────────────────────────────────────

    def print_theory(self, cosmo):
        """Print theory vs data with pulls for each tracer (debugging)."""
        theory = self.get_theory_vector(cosmo)
        sigma  = np.sqrt(np.diag(self.cov))
        params = ['qiso', 'qap', 'df', 'dm']

        chi2 = -2 * self(cosmo)
        print(f"FS_DESI ShapeFit  chi2={chi2:.3f}  logL={self(cosmo):.3f}")
        print(f"{'Tracer':<12} {'param':<6} {'theory':>9}  {'data':>9}  "
              f"{'sigma':>8}  {'pull':>7}")
        print("-" * 58)
        for i, (tracer, z) in enumerate(zip(self.tracers, self.z_eff)):
            for j, par in enumerate(params):
                idx  = i*self.n_per + j
                pull = (theory[idx] - self.data[idx]) / sigma[idx]
                print(f"{tracer:<12} {par:<6} {theory[idx]:>9.5f}  "
                      f"{self.data[idx]:>9.5f}  {sigma[idx]:>8.5f}  "
                      f"{pull:>+7.2f}")

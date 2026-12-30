import os
import warnings
import numpy as np
from collections import OrderedDict

from SERTAO.cosmology import GenericCosmology

# ---------------- Likelihoods ---------------- #
from likelihoods.BAO_DESI import DESIBAOLikelihood
from likelihoods.BAO_2D import BAOAngular
from likelihoods.CC import CC
from likelihoods.rsd_likelihood import RSDFastLikelihood
from likelihoods.f_likelihood import fFastLikelihood

from likelihoods.PP import PantheonPlusLikelihood
from likelihoods.PP_SHOES import PantheonPlusSHOESLikelihood
from likelihoods.Union3 import Union3Likelihood
from likelihoods.DES_Dovekie import DESDovekieLikelihood
from likelihoods.BBN import BBNLikelihood
from likelihoods.CMBTheta import CMBThetaLikelihood
from likelihoods.CMB_acoustic import CMBAcousticLikelihood
from likelihoods.FS_DESI import FSDESILikelihood


# ==============================================================
# Planck 2018 baseline values.
# ==============================================================
PLANCK_DEFAULTS = {
    "H0":        67.36,
    "Omega_b":   0.04930,
    "Omega_cdm": 0.26442,
    "Omega_k":   0.0,
    "sigma8":    0.8101,
    "Neff":      3.044,
    "sum_m":     0.06,      # eV
    "nu_masses": "single",
    "M_B":       None,
    "Mcal":      None,
}


# ==============================================================
# Bounded LRU cache
# ==============================================================

class _BoundedLRUCache:
    __slots__ = ("_data", "_maxsize", "hits", "misses")

    def __init__(self, maxsize: int = 50_000):
        self._data: OrderedDict = OrderedDict()
        self._maxsize = maxsize
        self.hits = 0
        self.misses = 0

    def get(self, key):
        try:
            value = self._data[key]
            self._data.move_to_end(key)
            self.hits += 1
            return value
        except KeyError:
            self.misses += 1
            return None

    def set(self, key, value):
        if key in self._data:
            self._data.move_to_end(key)
        else:
            if len(self._data) >= self._maxsize:
                self._data.popitem(last=False)
            self._data[key] = value

    def clear(self):
        self._data.clear()
        self.hits = 0
        self.misses = 0

    def __len__(self):
        return len(self._data)

    @property
    def info(self):
        total = self.hits + self.misses
        rate  = self.hits / total if total else 0.0
        return {
            "size":     len(self._data),
            "maxsize":  self._maxsize,
            "hits":     self.hits,
            "misses":   self.misses,
            "hit_rate": f"{rate:.1%}",
        }


# ==============================================================
# LikelihoodEngine
# ==============================================================

class LikelihoodEngine:
    """
    Engine for combining cosmological likelihoods.

    Supported datasets
    ------------------
    "BBN"            Primordial nucleosynthesis prior on omega_b h^2
    "CMB θ*"         Compressed Planck CMB: R, l_a, omega_b h^2
    "CMB_PR4"        Planck PR4 prior on theta*, omega_b and omega_bc, valid
                     for free neutrino masses and late dark energy.
    "CMB_PR4_ACT_SPT" The same with ACT DR6 and SPT-3G D1.
                     Only one CMB dataset can be used at a time.
    "BAO_DESI_DR1"   DESI DR1 BAO (7 redshift bins)
    "BAO_DESI_DR2"   DESI DR2 BAO (7 redshift bins). Supersedes DR1.
    "BAO_2D"         Angular BAO (2D)
    "CC"             Cosmic Chronometers H(z)
    "RSD"            Redshift-Space Distortions f*sigma8(z)
    "f"              Growth rate f(z)
    "FS_DESI"        DESI DR1 Full Shape + BAO — ShapeFit (6 tracers, 24 params)
                     Cannot be combined with BAO_DESI_DR1 or BAO_DESI_DR2.
                     Requires: sigma8 in priors; HDF5 files in data/FS_DESI_DR1/
    "Pantheon+"      SNe Ia Pantheon+ (1590 light curves, z > 0.01).
                     Requires: M_B in priors.
    "Pantheon+SHOES" Pantheon+ with SH0ES anchor. Requires: M_B in priors.
    "Union3"         SNe Ia Union 3.0. Requires: Mcal in priors.

    "DES_Dovekie"    DES-Dovekie SNe Ia (1820 SNe Ia, 0.025<z<1.14).
                     M is analytically marginalized — no nuisance parameter needed.
                     Cannot be combined with Pantheon+ or Union3.

    compress_sne : evaluate Pantheon+ and DES_Dovekie from ~60 distances
                   (error < 0.005 in chi2) instead of the full covariance.
                   False is ~5-10 times slower; only needed if H(z) has
                   features narrower than ~0.03 in ln(1+z).
    """

    _KNOWN_DATASETS = {
        "BBN", "CMB θ*", "CMB_PR4", "CMB_PR4_ACT_SPT",
        "BAO_DESI_DR1", "BAO_DESI_DR2", "BAO_2D",
        "CC",
        "RSD", "f",
        "FS_DESI",
        "Pantheon+", "Pantheon+SHOES", "Union3", "DES_Dovekie",
    }

    # Their theory needs r_d or r_s(z*), hence H(z) in the early universe
    SOUND_HORIZON_DATASETS = {
        "BAO_DESI_DR1", "BAO_DESI_DR2", "BAO_2D", "FS_DESI", "CMB θ*",
        "CMB_PR4", "CMB_PR4_ACT_SPT",
    }

    def __init__(
        self,
        datasets,
        data_dir=os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "data"),
        use_cache=True,
        cache_maxsize=50_000,
        fixed_params=None,
        compress_sne=True,
    ):
        self.datasets  = list(datasets)
        self.data_dir  = data_dir
        self.use_cache = use_cache

        self.check_datasets(self.datasets)
        bao = [d for d in self.datasets if d.startswith("BAO_DESI_DR")]
        cmb = [d for d in self.datasets if d.startswith("CMB_")]

        # ── Fixed / default parameters ────────────────────────
        self._given = dict(fixed_params or {})
        self._fixed = {**PLANCK_DEFAULTS, **self._given}

        # ── LRU cache ─────────────────────────────────────────
        self._cache = _BoundedLRUCache(maxsize=cache_maxsize)

        # ── Instantiate likelihoods ───────────────────────────
        self.bbn      = BBNLikelihood()                       if "BBN"           in datasets else None
        self.cmb      = CMBThetaLikelihood()                  if "CMB θ*"        in datasets else None
        if cmb:
            self.cmb  = CMBAcousticLikelihood(cmb[0], data_dir)
        self.cc       = CC(data_dir)                          if "CC"            in datasets else None
        self.bao_2d   = BAOAngular(data_dir)                  if "BAO_2D"        in datasets else None
        self.rsd      = RSDFastLikelihood(data_dir)           if "RSD"           in datasets else None
        self.f        = fFastLikelihood(data_dir)             if "f"             in datasets else None
        self.fs_desi  = FSDESILikelihood(data_dir)            if "FS_DESI"       in datasets else None
        self.pp       = PantheonPlusLikelihood(data_dir, compress=compress_sne)      if "Pantheon+"     in datasets else None
        self.pps      = PantheonPlusSHOESLikelihood(data_dir, compress=compress_sne) if "Pantheon+SHOES" in datasets else None
        self.u3       = Union3Likelihood(data_dir)            if "Union3"        in datasets else None
        self.dov      = DESDovekieLikelihood(data_dir, compress=compress_sne)        if "DES_Dovekie"   in datasets else None
        self.bao_desi = DESIBAOLikelihood(bao[0][-3:], data_dir) if bao else None

        # ── Model and parameters of the cached values ─────────
        self._context = None
        self._idx_cdm = None
        self._idx_b   = None

    @classmethod
    def check_datasets(cls, datasets):
        """Raise ValueError for unknown datasets or for data counted twice."""
        if "BAO_DESI" in datasets:
            raise ValueError("'BAO_DESI' is ambiguous: use 'BAO_DESI_DR2' "
                             "(current) or 'BAO_DESI_DR1'.")
        unknown = sorted(set(datasets) - cls._KNOWN_DATASETS)
        if unknown:
            raise ValueError(f"Unknown dataset(s): {', '.join(unknown)}. "
                             f"Available: {', '.join(sorted(cls._KNOWN_DATASETS))}")
        repeated = sorted({d for d in datasets if list(datasets).count(d) > 1})
        if repeated:
            raise ValueError(f"Repeated dataset(s): {', '.join(repeated)}")

        bao = [d for d in datasets if d.startswith("BAO_DESI_DR")]
        if len(bao) > 1:
            raise ValueError("BAO_DESI_DR1 and BAO_DESI_DR2 cannot be used "
                             "simultaneously: DR2 contains the DR1 data.")
        if bao and "FS_DESI" in datasets:
            raise ValueError(f"FS_DESI and {bao[0]} cannot be used "
                             "simultaneously: the FS_DESI data vector already "
                             "includes the DESI DR1 reconstructed BAO. "
                             "Use one of them.")
        cmb = [d for d in datasets if d.startswith("CMB")]
        if len(cmb) > 1:
            raise ValueError(f"{' and '.join(cmb)} cannot be used "
                             "simultaneously: all of them contain the Planck "
                             "spectra.")
        sne = [d for d in datasets if d in ("Pantheon+", "Pantheon+SHOES",
                                            "Union3", "DES_Dovekie")]
        if len(sne) > 1:
            raise ValueError(f"{' and '.join(sne)} cannot be used "
                             "simultaneously: the supernova samples overlap.")

    # ==========================================================
    # Internal helpers
    # ==========================================================

    def _init_indices(self, priors):
        names = list(priors.keys())
        if (self.rsd or self.fs_desi) and not (
                "sigma8" in names or "sigma8" in self._given):
            warnings.warn("RSD and FS_DESI depend on sigma8, which was not "
                          "given: using the Planck value "
                          f"{self._fixed['sigma8']}.", UserWarning)
        self._idx_cdm = names.index("Omega_cdm") if "Omega_cdm" in names else None
        self._idx_b   = names.index("Omega_b")   if "Omega_b"   in names else None

    @staticmethod
    def _make_cache_key(theta):
        return np.round(theta, 10).tobytes()

    def _build_params(self, priors, theta):
        p = dict(self._fixed)
        p.update(zip(priors.keys(), theta))
        return p

    def _cosmology(self, p, H_model):
        return GenericCosmology(
            lambda z: H_model(z, p),
            H0=p["H0"],
            Omega_m=p["Omega_m"],
            Omega_b=p["Omega_b"],
            sigma8_0=p.get("sigma8", self._fixed["sigma8"]),
            Neff=p.get("Neff", self._fixed.get("Neff", 3.044)),
            omega_nu=p["sum_m"] / 93.14,
            Omega_k=p["Omega_k"],
        )

    def _early_omega_m_guard(self, theta):
        if self._idx_cdm is None and self._idx_b is None:
            return False
        Omega_cdm = (float(theta[self._idx_cdm])
                     if self._idx_cdm is not None
                     else self._fixed.get("Omega_cdm", 0.0))
        Omega_b   = (float(theta[self._idx_b])
                     if self._idx_b is not None
                     else self._fixed.get("Omega_b", 0.0))
        return not (
            0.0 < Omega_cdm < 1.0
            and 0.0 < Omega_b   < 1.0
            and Omega_cdm + Omega_b < 1.0
        )

    # ==========================================================
    # Public API
    # ==========================================================

    @property
    def cache_info(self):
        return self._cache.info

    def clear_cache(self):
        self._cache.clear()

    def derived(self, samples, priors, H_model):
        """
        Derived parameters for each row of `samples`: {name: array}.

        Omega_m   cdm + baryons, without neutrinos
        omega_b   Omega_b h^2
        S8        sigma8 (Omega_m / 0.3)^0.5, if sigma8 is sampled
        rd        sound horizon at the drag epoch in Mpc, if a dataset uses it;
                  nan where the model has no solution

        Names that are already sampled are left out.
        """
        points = [self._build_params(priors, theta) for theta in samples]
        H0, cdm, b = (np.array([p[k] for p in points], dtype=float)
                      for k in ("H0", "Omega_cdm", "Omega_b"))
        out = {"Omega_m": cdm + b, "omega_b": b * (H0 / 100.0)**2}
        if "sigma8" in priors:
            out["S8"] = (np.array([p["sigma8"] for p in points])
                         * np.sqrt(out["Omega_m"] / 0.3))
        if self.SOUND_HORIZON_DATASETS & set(self.datasets):
            for p, Omega_m in zip(points, out["Omega_m"]):
                p["Omega_m"] = Omega_m
            out["rd"] = np.array([self._cosmology(p, H_model).rd_sound_horizon()
                                  for p in points])
        return {k: v for k, v in out.items() if k not in priors}

    def sne_compression_error(self, theta, priors, H_model):
        """
        |chi2 compressed - chi2 full| of the supernovae at one point, or None
        without a compressed sample. It is large if H(z) has sharp features.
        """
        lik = self.pp or self.pps or self.dov
        if lik is None:
            return None
        p = self._build_params(priors, theta)
        p["Omega_m"] = p["Omega_cdm"] + p["Omega_b"]
        cosmo = self._cosmology(p, H_model)
        M     = 0.0 if lik is self.dov else p["M_B"]
        return 2.0 * abs(lik.loglkl(cosmo, M)[0] - lik.loglkl_full(cosmo, M)[0])

    # ----------------------------------------------------------

    def log_likelihood(
        self,
        theta,
        priors,
        H_model,
        pre_check=None,
        debug=False,
    ):
        """
        Compute the total log-likelihood for parameter vector ``theta``.

        Parameters
        ----------
        theta     : array-like
        priors    : dict  whose keys name the elements of theta
        H_model   : callable  H_model(z, p) -> H(z) in km/s/Mpc
        pre_check : callable, optional  pre_check(p) -> bool
        debug     : bool

        Returns
        -------
        float — total log-likelihood, or -inf if rejected.
        """
        theta = np.asarray(theta, dtype=np.float64)

        # The cached values belong to one model and one set of parameters
        context = (H_model, pre_check, *priors)
        if context != self._context:
            self._init_indices(priors)
            self.clear_cache()
            self._context = context

        # ── LRU cache ─────────────────────────────────────────
        key = None
        if self.use_cache:
            key = self._make_cache_key(theta)
            cached = self._cache.get(key)
            if cached is not None:
                return cached

        # ── Early Omega_m guard ───────────────────────────────
        if self._early_omega_m_guard(theta):
            if debug:
                print("[engine] rejected: Omega_m outside (0, 1)")
            return -np.inf

        # ── Build parameter dict ──────────────────────────────
        p = self._build_params(priors, theta)
        p["Omega_m"] = p["Omega_cdm"] + p["Omega_b"]

        # ── Optional pre-check ────────────────────────────────
        if pre_check is not None and not pre_check(p):
            if debug:
                print("[engine] rejected by pre_check")
            return -np.inf

        cosmo = self._cosmology(p, H_model)

        # H_model returns nan where the model is unphysical
        if not np.all(np.isfinite(cosmo.distance_grid()[1])):
            if debug:
                print("[engine] rejected: H(z) is not finite")
            return -np.inf

        logL = 0.0

        def _add(name, value):
            nonlocal logL
            if not np.isfinite(value):
                if debug:
                    print(f"[engine] rejected by {name}: logL={value}")
                return False
            logL += value
            return True

        # ================================================================
        # Likelihoods — cheap → expensive for early short-circuit
        # ================================================================

        # 1. BBN 
        if self.bbn:
            l, _ = self.bbn.loglkl(p["H0"], p["Omega_b"])
            if not _add("BBN", l):
                return -np.inf

        # 2. Compressed CMB
        if self.cmb:
            l, _ = self.cmb.loglike(cosmo)
            if not _add("CMB", l):
                return -np.inf

        # 3. BAO DESI 
        if self.bao_desi:
            l, _ = self.bao_desi.loglkl(cosmo)
            if not _add("BAO_DESI", l):
                return -np.inf

        # 4. BAO Angular 2D
        if self.bao_2d:
            l = self.bao_2d(cosmo)
            if not _add("BAO_2D", l):
                return -np.inf

        # 5. Cosmic Chronometers 
        if self.cc:
            l = self.cc(cosmo)
            if not _add("CC", l):
                return -np.inf

        # 6. RSD 
        if self.rsd:
            l = self.rsd(cosmo)
            if not _add("RSD", l):
                return -np.inf

        # 7. Growth rate f(z)
        if self.f:
            l = self.f(cosmo)
            if not _add("f(z)", l):
                return -np.inf

        # 8. Full Shape DESI — ShapeFit
        if self.fs_desi:
            l = self.fs_desi(cosmo)
            if not _add("FS_DESI", l):
                return -np.inf

        # 9. SNe Ia 
        if self.pp:
            M_B = p.get("M_B")
            if M_B is None:
                if debug:
                    print("[engine] rejected: M_B not provided for Pantheon+")
                return -np.inf
            l, _ = self.pp.loglkl(cosmo, M_B=M_B)
            if not _add("Pantheon+", l):
                return -np.inf

        if self.pps:
            M_B = p.get("M_B")
            if M_B is None:
                if debug:
                    print("[engine] rejected: M_B not provided for Pantheon+SHOES")
                return -np.inf
            l, _ = self.pps.loglkl(cosmo, M_B=M_B)
            if not _add("Pantheon+SHOES", l):
                return -np.inf

        if self.u3:
            Mcal = p.get("Mcal")
            if Mcal is None:
                if debug:
                    print("[engine] rejected: Mcal not provided for Union3")
                return -np.inf
            l, _ = self.u3.loglkl(cosmo, Mcal)
            if not _add("Union3", l):
                return -np.inf

        if self.dov:
            # M is analytically marginalized inside DES_Dovekie
            l, _ = self.dov(cosmo, M=0.0)
            if not _add("DES_Dovekie", l):
                return -np.inf

        # ── Store in cache ────────────────────────────────────
        if self.use_cache and key is not None:
            self._cache.set(key, logL)

        return logL

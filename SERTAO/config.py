"""
Run configuration in YAML.

    name: LCDM_desi                    # root of the output files
    model: LCDM                        # module in theory_models/
    datasets: [BAO_DESI_DR2, BBN]
    params:                            # EVERY parameter of the analysis
      H0:        [40, 90]              # interval: sampled, uniform prior
      Omega_cdm: [0.10, 0.50]
      Omega_b:   {mean: 0.049, sigma: 0.001}   # Gaussian prior; optional min, max
      Omega_k:   0.0                   # number: fixed. 0 = flat
      sum_m:     0.06
      nu_masses: single                # or degenerate, normal, inverted
      Neff:      3.044
    sampler: {nlive: 300, dlogz: 0.1}  # optional; or {name: nautilus}
    output: chains/                    # optional
    compress_sne: true                 # optional; false = full covariance

Nothing is assumed silently: a missing, unused or misspelled entry raises
ConfigError.
"""

import datetime
import difflib
import importlib
import math
import os
import platform
import re
import subprocess
from dataclasses import dataclass, field

import numpy as np
import yaml

from SERTAO.cosmology import GenericCosmology
from SERTAO.engine import PLANCK_DEFAULTS, LikelihoodEngine
from SERTAO.neutrinos import MASS_CONFIGS, minimum_sum
from SERTAO.priors import Gaussian, extremes, is_prior
from SERTAO.samplers import sampler_options

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "theory_models")

_KEYS    = ("name", "model", "datasets", "params", "sampler", "output",
            "compress_sne")
_OUTPUT  = "chains"
_GAUSSIAN = ("mean", "sigma", "min", "max")

# Used by the engine for every model, with suggested values
_COMMON_PARAMS = {
    "H0":        (40.0, 90.0),
    "Omega_cdm": (0.10, 0.50),
    "Omega_b":   (0.02, 0.08),
    "Omega_k":   PLANCK_DEFAULTS["Omega_k"],
    "sum_m":     PLANCK_DEFAULTS["sum_m"],
    "nu_masses": PLANCK_DEFAULTS["nu_masses"],
    "Neff":      PLANCK_DEFAULTS["Neff"],
}

# Needed by some datasets, with a reasonable prior
_DATASET_PARAMS = {
    "Pantheon+":      {"M_B":    (-21.0, -18.0)},
    "Pantheon+SHOES": {"M_B":    (-21.0, -18.0)},
    "Union3":         {"Mcal":   (-20.0, -17.0)},
    "RSD":            {"sigma8": (0.5, 1.0)},
    "FS_DESI":        {"sigma8": (0.5, 1.0)},
}


class ConfigError(ValueError):
    """The configuration cannot be used."""


@dataclass
class RunConfig:
    name:     str
    model:    str
    datasets: list
    params:   dict            # {name: (min, max) or Gaussian if sampled, or value}
    sampler:  dict            # name and options, see samplers.py
    output:   str
    compress_sne: bool = True
    notes:    list = field(default_factory=list)     # warnings for the user

    @property
    def priors(self):
        return {k: v for k, v in self.params.items() if is_prior(v)}

    @property
    def fixed(self):
        return {k: v for k, v in self.params.items() if not is_prior(v)}

    def to_yaml(self):
        """Complete configuration, plus the code version as a comment."""
        body = {
            "name": self.name, "model": self.model, "datasets": self.datasets,
            "params": {k: _to_yaml(v) for k, v in self.params.items()},
            "sampler": self.sampler,
            "output": self.output,
            "compress_sne": self.compress_sne,
        }
        return (f"# Configuration used by run.py, "
                f"{datetime.datetime.now():%Y-%m-%d %H:%M}\n"
                f"# code: {_code_version()}\n"
                + yaml.safe_dump(body, sort_keys=False, allow_unicode=True,
                                 default_flow_style=None))


def load_config(path, **overrides):
    """
    Read and validate a configuration file.

    overrides : sampler (its name), nlive, dlogz, n_eff, output; replace the
                values of the file if not None
    """
    raw = _read(path)
    try:
        return _validate(raw, {k: v for k, v in overrides.items() if v is not None})
    except ConfigError as exc:
        raise ConfigError(f"{path}: {exc}") from None


def load_model(name):
    """Import theory_models/<name>.py, which defines H_model and PRIORS."""
    module = f"theory_models.{name}"
    try:
        model = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name != module:
            raise
        known = sorted(f[:-3] for f in os.listdir(MODELS_DIR)
                       if f.endswith(".py") and not f.startswith("_"))
        raise ConfigError(f"unknown model {name!r}{_suggest(name, known)}. "
                          f"Available: {', '.join(known)}") from None
    missing = [a for a in ("H_model", "PRIORS") if not hasattr(model, a)]
    if missing:
        raise ConfigError(f"theory_models/{name}.py does not define "
                          f"{' and '.join(missing)}")
    return model


# ── Reading ───────────────────────────────────────────────────────

class _Loader(yaml.SafeLoader):
    """SafeLoader that refuses repeated keys instead of keeping the last."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key, _ in node.value:
            if key.value in seen:
                raise ConfigError(f"line {key.start_mark.line + 1}: "
                                  f"{key.value!r} is repeated")
            seen.add(key.value)
        return super().construct_mapping(node, deep)


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            raw = yaml.load(f, _Loader)
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc.strerror}") from None
    except (yaml.YAMLError, ConfigError) as exc:
        raise ConfigError(f"{path}: {exc}") from None
    if raw is None:
        raise ConfigError(f"{path}: the file is empty")
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected the entries name, model, "
                          "datasets and params")
    return raw


# ── Validation ────────────────────────────────────────────────────

def _validate(raw, overrides):
    _check_keys(raw, _KEYS, "")
    for key in ("name", "model", "datasets", "params"):
        if raw.get(key) is None:
            raise ConfigError(f"'{key}' is missing")

    name = str(raw["name"])
    if not re.fullmatch(r"[\w.+-]+", name):
        raise ConfigError(f"name: {name!r} is used in file names; use only "
                          "letters, digits and . _ + -")

    datasets = raw["datasets"]
    if not isinstance(datasets, list) or not datasets:
        raise ConfigError("datasets: expected a list, e.g. [BAO_DESI_DR2, BBN]")
    datasets = [str(d) for d in datasets]
    known    = sorted(LikelihoodEngine._KNOWN_DATASETS)
    for d in datasets:
        if d not in known and d != "BAO_DESI":       # the engine explains this one
            raise ConfigError(f"unknown dataset {d!r}{_suggest(d, known)}. "
                              f"Available: {', '.join(known)}")
    try:
        LikelihoodEngine.check_datasets(datasets)
    except ValueError as exc:
        raise ConfigError(f"datasets: {exc}") from None

    model  = load_model(str(raw["model"]))
    params = _params(raw["params"], str(raw["model"]), model, datasets)
    _check_model_accepts(str(raw["model"]), model, params, datasets)

    notes   = []
    sampler = _sampler(raw.get("sampler") or {}, overrides,
                       sum(map(is_prior, params.values())), notes)
    cmb = [d for d in datasets if d.startswith("CMB")]
    if "BBN" in datasets and cmb:
        notes.append(f"BBN and {cmb[0]} both contain the Planck omega_b h^2: it is "
                     "counted twice and its error is underestimated. "
                     "Consider removing BBN.")
    if cmb and params["Neff"] != PLANCK_DEFAULTS["Neff"]:
        notes.append(f"{cmb[0]} was compressed with N_eff = 3.044: with another "
                     "value the result is not reliable. To measure N_eff, use the "
                     "full CMB likelihoods.")
    if "RSD" in datasets and "f" in datasets:
        notes.append("RSD and f are compilations that seem to share measurements "
                     "of the same surveys (e.g. the point at z = 1.40), which "
                     "would be counted twice. Consider removing f.")

    compress = raw.get("compress_sne", True)
    if not isinstance(compress, bool):
        raise ConfigError(f"compress_sne: expected true or false, got {compress!r}")

    output = str(overrides.get("output", raw.get("output") or _OUTPUT))
    return RunConfig(name, str(raw["model"]), datasets, params, sampler,
                     os.path.normpath(output), compress, notes)


def _sampler(given, overrides, n_params, notes):
    """Name and options of the sampler, from the file and the command line."""
    if not isinstance(given, dict):
        raise ConfigError("sampler: expected e.g. {nlive: 300, dlogz: 0.1}")
    name, old = overrides.get("sampler"), str(given.get("name", "dynesty"))
    if name is not None and name != old:
        if set(given) - {"name"}:
            notes.append(f"the file has the options of {old} in sampler: they are not used "
                         f"with {name}, which has its defaults")
        given = {"name": name}
    given = {**given, **{k: overrides[k] for k in ("nlive", "dlogz", "n_eff")
                         if k in overrides}}
    try:
        return sampler_options(given, n_params)
    except ValueError as exc:
        raise ConfigError(f"sampler: {exc}") from None


def _params(raw, model_name, model, datasets):
    """{name: (min, max) or number}, checked against what the run needs."""
    if not isinstance(raw, dict):
        raise ConfigError("params: expected 'name: [min, max]', "
                          "'name: {mean: ..., sigma: ...}' or 'name: value'")

    # What the run needs, who needs it and a suggested value
    needed = {k: (v, f"the model {model_name}") for k, v in model.PRIORS.items()}
    for k, v in _COMMON_PARAMS.items():
        needed.setdefault(k, (v, "every model"))
    for d in datasets:
        for k, v in _DATASET_PARAMS.get(d, {}).items():
            needed.setdefault(k, (v, d))

    raw = {str(k): v for k, v in raw.items()}
    for k in raw:
        if k not in needed:
            raise ConfigError(f"params: {k!r} is not used by the model {model_name} "
                              f"or by the datasets{_suggest(k, needed)}")
    missing = [k for k in needed if k not in raw]
    if missing:
        lines = [f"      {k}: {_format(needed[k][0])}   # used by {needed[k][1]}"
                 for k in missing]
        raise ConfigError("params: every parameter must be listed. Add, for "
                          "example ([min, max] = sampled, number = fixed):\n"
                          + "\n".join(lines))

    params = {k: _param(k, v) for k, v in raw.items()}
    if not any(map(is_prior, params.values())):
        raise ConfigError("params: nothing to be sampled; give at least one "
                          "[min, max]")
    return params


def _param(name, v):
    """(min, max), Gaussian or fixed value of one parameter."""
    where = f"params: {name}"
    if name == "nu_masses":
        if v not in MASS_CONFIGS:
            raise ConfigError(f"{where}: expected {', '.join(MASS_CONFIGS)}; "
                              f"got {v!r}{_suggest(v, MASS_CONFIGS)}")
        return v
    if isinstance(v, dict):
        _check_keys(v, _GAUSSIAN, f"{where}: ")
        for key in ("mean", "sigma"):
            if key not in v:
                raise ConfigError(f"{where}: '{key}' is missing. A Gaussian prior "
                                  "is {mean: ..., sigma: ...}, with optional "
                                  "min and max")
        try:
            return Gaussian(**{k: _number(x, f"{where}: {k}") for k, x in v.items()})
        except ConfigError:
            raise
        except ValueError as exc:
            raise ConfigError(f"{where}: {exc}") from None
    if isinstance(v, list):
        if len(v) != 2:
            raise ConfigError(f"{where}: expected [min, max], got {v}")
        lo, hi = (_number(x, where) for x in v)
        if not lo < hi:
            raise ConfigError(f"{where}: min must be < max, got {v}")
        return lo, hi
    return _number(v, where)


def _check_model_accepts(name, model, params, datasets):
    """
    Evaluate H(z), and the sound horizon if it is used, at the limits of the
    priors, to stop now and not hours later.
    """
    ranges = {k: extremes(v) if is_prior(v) else (v, v) for k, v in params.items()}

    lowest, needed = ranges["sum_m"][0], minimum_sum(params["nu_masses"])
    if lowest < needed:
        advice = f" Add min: {math.ceil(needed * 1e4) / 1e4:g}." if isinstance(
            params["sum_m"], Gaussian) else ""
        raise ConfigError(f"params: sum_m can be {lowest:.4g} eV, but nu_masses: "
                          f"{params['nu_masses']} needs at least {needed:.4f} eV."
                          + advice)

    for i, end in enumerate(("lower", "upper")):
        p = {k: v[i] for k, v in ranges.items()}
        try:
            with np.errstate(all="ignore"):
                model.H_model(np.array([0.0, 1.0]), p)
                if LikelihoodEngine.SOUND_HORIZON_DATASETS & set(datasets):
                    GenericCosmology(lambda z: model.H_model(z, p), p["H0"],
                                     p["Omega_cdm"] + p["Omega_b"], p["Omega_b"],
                                     Neff=p["Neff"]).rd_sound_horizon()
        except Exception as exc:
            raise ConfigError(f"params: the model fails at the {end} prior limits: "
                              f"{type(exc).__name__}: {exc}") from None

    # The distances are curved by the engine; H(z) must be curved by the model
    if params["Omega_k"] != 0.0:
        for t in (0.5, 0.25, 0.75, 0.0, 1.0):
            p = {k: v[0] if isinstance(v[0], str) else (1 - t) * v[0] + t * v[1]
                 for k, v in ranges.items()}
            with np.errstate(all="ignore"):
                H = [np.asarray(model.H_model(np.array([1.0]), {**p, "Omega_k": k}))
                     for k in (0.0, 0.01)]
            if np.all(np.isfinite(H)):
                if np.array_equal(*H):
                    raise ConfigError(f"params: H_model of {name} ignores Omega_k. "
                                      "Use Omega_k: 0.0, or add curvature to the "
                                      "model as in theory_models/LCDM.py")
                break


def _number(x, where):
    # PyYAML reads 1e-3 as a string and yes/no as booleans
    try:
        if isinstance(x, bool):
            raise ValueError
        value = float(x)
    except (TypeError, ValueError):
        raise ConfigError(f"{where}: expected a number, got {x!r}") from None
    if not math.isfinite(value):
        raise ConfigError(f"{where}: expected a finite number, got {x!r}")
    return value


def _check_keys(raw, allowed, where):
    for k in raw:
        if k not in allowed:
            raise ConfigError(f"{where}unknown entry {k!r}{_suggest(k, allowed)}. "
                              f"Allowed: {', '.join(allowed)}")


def _suggest(word, options):
    close = difflib.get_close_matches(str(word), list(options))
    return f" (did you mean {' or '.join(close)}?)" if close else ""


def _to_yaml(v):
    if isinstance(v, Gaussian):
        return {k: getattr(v, k) for k in _GAUSSIAN if math.isfinite(getattr(v, k))}
    return list(v) if isinstance(v, tuple) else v


def _format(v):
    return f"[{v[0]}, {v[1]}]" if isinstance(v, tuple) else str(v)


def _code_version():
    def git(*args):
        return subprocess.run(["git", "-C", ROOT, *args], capture_output=True,
                              text=True, check=True, timeout=10).stdout.strip()
    try:
        commit  = git("rev-parse", "--short", "HEAD")
        changed = git("status", "--porcelain", "--", "run.py", "SERTAO",
                      "likelihoods", "theory_models", "data",
                      ":(exclude)*__pycache__*")
        commit += " + uncommitted changes" if changed else ""
    except (OSError, subprocess.SubprocessError):
        commit = "unknown version"
    return f"{commit}, Python {platform.python_version()}"

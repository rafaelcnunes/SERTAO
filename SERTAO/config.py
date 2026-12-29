"""
Run configuration in YAML.

    name: LCDM_desi                    # root of the output files
    model: LCDM                        # module in theory_models/
    datasets: [BAO_DESI_DR2, BBN]
    params:                            # EVERY parameter of the analysis
      H0:        [40, 90]              # interval: sampled, uniform prior
      Omega_cdm: [0.10, 0.50]
      Omega_b:   [0.02, 0.08]
      sum_m:     0.06                  # number: fixed
      Neff:      3.044
    sampler: {nlive: 300, dlogz: 0.1}  # optional; method: rwalk or unif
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
from SERTAO.MCMC import METHODS

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "theory_models")

_KEYS    = ("name", "model", "datasets", "params", "sampler", "output",
            "compress_sne")
_SAMPLER = {"nlive": 300, "dlogz": 0.1, "method": "rwalk"}
_OUTPUT  = "chains"

# Used by the engine for every model, with suggested values
_COMMON_PARAMS = {
    "H0":        (40.0, 90.0),
    "Omega_cdm": (0.10, 0.50),
    "Omega_b":   (0.02, 0.08),
    "sum_m":     PLANCK_DEFAULTS["sum_m"],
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
    params:   dict            # {name: (min, max) if sampled, or float if fixed}
    nlive:    int
    dlogz:    float
    output:   str
    method:   str = "rwalk"
    compress_sne: bool = True
    notes:    list = field(default_factory=list)     # warnings for the user

    @property
    def priors(self):
        return {k: v for k, v in self.params.items() if isinstance(v, tuple)}

    @property
    def fixed(self):
        return {k: v for k, v in self.params.items() if not isinstance(v, tuple)}

    def to_yaml(self):
        """Complete configuration, plus the code version as a comment."""
        body = {
            "name": self.name, "model": self.model, "datasets": self.datasets,
            "params": {k: list(v) if isinstance(v, tuple) else v
                       for k, v in self.params.items()},
            "sampler": {"nlive": self.nlive, "dlogz": self.dlogz,
                        "method": self.method},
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

    overrides : nlive, dlogz, output; replace the values of the file if not None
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
    _check_model_accepts(model, params, datasets)

    sampler = raw.get("sampler") or {}
    if not isinstance(sampler, dict):
        raise ConfigError("sampler: expected e.g. {nlive: 300, dlogz: 0.1}")
    _check_keys(sampler, _SAMPLER, "sampler: ")
    sampler = {**_SAMPLER, **sampler,
               **{k: v for k, v in overrides.items() if k in _SAMPLER}}
    nlive, dlogz = (_number(sampler[k], f"sampler: {k}") for k in ("nlive", "dlogz"))
    if nlive != int(nlive) or nlive < 1:
        raise ConfigError(f"sampler: nlive must be a positive integer, got {nlive}")
    if dlogz <= 0:
        raise ConfigError(f"sampler: dlogz must be > 0, got {dlogz}")
    if sampler["method"] not in METHODS:
        raise ConfigError(f"sampler: unknown method {sampler['method']!r}. "
                          f"Available: {', '.join(METHODS)}")

    notes = []
    if "BBN" in datasets and "CMB θ*" in datasets:
        notes.append("BBN and CMB θ* both contain the Planck omega_b h^2: it is "
                     "counted twice and its error is underestimated. "
                     "Consider removing BBN.")
    if "RSD" in datasets and "f" in datasets:
        notes.append("RSD and f are compilations that seem to share measurements "
                     "of the same surveys (e.g. the point at z = 1.40), which "
                     "would be counted twice. Consider removing f.")

    compress = raw.get("compress_sne", True)
    if not isinstance(compress, bool):
        raise ConfigError(f"compress_sne: expected true or false, got {compress!r}")

    output = str(overrides.get("output", raw.get("output") or _OUTPUT))
    return RunConfig(name, str(raw["model"]), datasets, params, int(nlive), dlogz,
                     os.path.normpath(output), str(sampler["method"]), compress,
                     notes)


def _params(raw, model_name, model, datasets):
    """{name: (min, max) or number}, checked against what the run needs."""
    if not isinstance(raw, dict):
        raise ConfigError("params: expected 'name: [min, max]' or 'name: value'")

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

    params = {}
    for k, v in raw.items():
        if isinstance(v, list):
            if len(v) != 2:
                raise ConfigError(f"params: {k}: expected [min, max], got {v}")
            lo, hi = (_number(x, f"params: {k}") for x in v)
            if not lo < hi:
                raise ConfigError(f"params: {k}: min must be < max, got {v}")
            params[k] = (lo, hi)
        else:
            params[k] = _number(v, f"params: {k}")
    if not any(isinstance(v, tuple) for v in params.values()):
        raise ConfigError("params: nothing to be sampled; give at least one "
                          "[min, max]")
    return params


def _check_model_accepts(model, params, datasets):
    """
    Evaluate H(z), and the sound horizon if it is used, at the prior corners,
    to stop now and not hours later.
    """
    for i in (0, 1):
        p = {k: v[i] if isinstance(v, tuple) else v for k, v in params.items()}
        try:
            with np.errstate(all="ignore"):
                model.H_model(np.array([0.0, 1.0]), p)
                if LikelihoodEngine.SOUND_HORIZON_DATASETS & set(datasets):
                    GenericCosmology(lambda z: model.H_model(z, p), p["H0"],
                                     p["Omega_cdm"] + p["Omega_b"], p["Omega_b"],
                                     Neff=p["Neff"]).rd_sound_horizon()
        except Exception as exc:
            raise ConfigError(f"params: the model fails at the "
                              f"{('lower', 'upper')[i]} prior limits: "
                              f"{type(exc).__name__}: {exc}") from None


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

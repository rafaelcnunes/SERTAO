"""
Options of the samplers, and what they have in common.

    sampler: {name: dynesty, nlive: 300, dlogz: 0.1, method: rwalk}
    sampler: {name: nautilus, nlive: 2000, n_eff: 10000}

dynesty   nested sampling (MCMC.py)
nautilus  importance nested sampling with neural networks (nautilus_run.py)
"""

import difflib
import importlib.util
import math
from dataclasses import dataclass

import numpy as np

# The defaults of Nautilus are its own, except for discard_exploration: the points
# of the exploration can bias log Z. In a 5D Gaussian with 500 live points it was
# -0.040 with them and -0.004 without them, for an error of 0.014.
OPTIONS = {
    "dynesty":  {"nlive": 300, "dlogz": 0.1, "method": "rwalk"},
    "nautilus": {"nlive": 2000, "n_eff": 10000, "f_live": 0.01,
                 "discard_exploration": True},
}
CHECKPOINTS = {"dynesty": ".pkl", "nautilus": ".h5"}      # file extension

# dynesty options of each sampling method. In a few dimensions unif needs ~3
# times fewer evaluations than rwalk; its efficiency drops above ~8.
METHODS = {
    "rwalk": {"sample": "rwalk", "walks": 20},
    "unif":  {"sample": "unif"},
}


def sampler_options(given, n_params=None):
    """
    All the options of a sampler, {name: ..., nlive: ...}, from those given.

    n_params : number of sampled parameters, to check if the sampler accepts it
    Raises ValueError if something cannot be used.
    """
    given = dict(given)
    name  = given.pop("name", "dynesty")
    if name not in OPTIONS:
        raise ValueError(f"unknown sampler {name!r}{_suggest(name, OPTIONS)}. "
                         f"Available: {', '.join(OPTIONS)}")
    options = OPTIONS[name]
    for key in given:
        if key not in options:
            owner = [s for s in OPTIONS if key in OPTIONS[s]]
            raise ValueError((f"{key} is an option of {owner[0]}, not of {name}" if owner else
                              f"unknown entry {key!r}{_suggest(key, options)}")
                             + f". Allowed: name, {', '.join(options)}")
    out = {"name": name, **options, **given}

    for key in ("nlive", "dlogz", "n_eff", "f_live"):
        if key in out:
            out[key] = _number(key, out[key])
    lowest = {"dynesty": 1, "nautilus": 50}[name]
    if out["nlive"] != int(out["nlive"]) or out["nlive"] < lowest:
        raise ValueError(f"nlive must be an integer of at least {lowest}, got {out['nlive']:g}")
    out["nlive"] = int(out["nlive"])

    if name == "dynesty":
        if out["dlogz"] <= 0:
            raise ValueError(f"dlogz must be > 0, got {out['dlogz']:g}")
        if out["method"] not in METHODS:
            raise ValueError(f"unknown method {out['method']!r}. "
                             f"Available: {', '.join(METHODS)}")
        return out

    if out["n_eff"] < 100:
        raise ValueError("n_eff is the effective number of samples of the posterior, e.g. "
                         f"10000, and must be at least 100, got {out['n_eff']:g}. The N_eff "
                         "of the neutrinos is Neff, in params")
    if out["n_eff"] == int(out["n_eff"]):
        out["n_eff"] = int(out["n_eff"])
    if not 0 < out["f_live"] < 1:
        raise ValueError(f"f_live must be between 0 and 1, got {out['f_live']:g}")
    if not isinstance(out["discard_exploration"], bool):
        raise ValueError("discard_exploration: expected true or false, got "
                         f"{out['discard_exploration']!r}")
    if n_params is not None and n_params < 2:
        raise ValueError("nautilus needs at least 2 sampled parameters; use dynesty")
    if not _installed("nautilus"):
        raise ValueError("nautilus is not installed: pip install nautilus-sampler")
    return out


def _installed(package):
    """Can it be imported? A broken installation is not hidden."""
    if importlib.util.find_spec(package) is None:
        return False
    try:
        importlib.import_module(package)
    except ModuleNotFoundError as exc:
        if exc.name != package:
            raise
        return False
    return True


def _number(key, value):
    # PyYAML reads 1e-3 as a string and yes/no as booleans
    try:
        if isinstance(value, bool):
            raise ValueError
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key}: expected a number, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{key}: expected a finite number, got {value!r}")
    return number


def _suggest(word, options):
    close = difflib.get_close_matches(str(word), list(options))
    return f" (did you mean {' or '.join(close)}?)" if close else ""


# ── Results ───────────────────────────────────────────────────────

@dataclass
class Result:
    """What a sampler gives at the end of a run."""
    samples:  np.ndarray
    weights:  np.ndarray       # their sum is 1
    loglikes: np.ndarray       # +ln L
    logZ:     float
    logZerr:  float
    calls:    int              # evaluations of the likelihood
    n_eff:    float            # effective number of samples
    niter:    int = None       # dynesty only
    dynesty:  object = None    # its results, to combine independent runs


def effective_samples(weights):
    return float(np.sum(weights)**2 / np.sum(np.square(weights)))


# ── Checkpoints ───────────────────────────────────────────────────

class CheckpointMismatch(RuntimeError):
    """The checkpoint cannot be continued by the requested analysis."""


def checkpoint_differences(old, likelihood, prior, options, points):
    """
    Compare a checkpoint with the requested analysis.

    Besides the declared settings, the stored log-likelihood of a few points
    is recomputed with the current code. This also catches changes in H(z),
    fixed parameters, data files or the library.

    old     : priors, datasets and options of the checkpoint
    options : {name: value} that cannot change
    points  : [(parameters, logL)] of the checkpoint
    """
    if old["priors"] != prior.signature():       # points are not comparable
        return [f"priors: {old['priors']} -> {prior.signature()}"]

    diffs = []
    new = likelihood._engine.datasets
    if set(old["datasets"]) != set(new):
        diffs.append(f"datasets: {old['datasets']} -> {new}")
    diffs += [f"{k}: {old[k]} -> {v}" for k, v in options.items() if old[k] != v]

    if not diffs:
        for v, logl in points:
            now = likelihood(v)
            if not abs(now - logl) < 1e-4:
                diffs.append(f"likelihood: logL = {logl:.4f} in the checkpoint, "
                             f"{now:.4f} now, for the same parameters "
                             "(model, fixed parameters, data or code changed)")
                break
    return diffs


def some_points(x, logl, n=5):
    """A few (x, logL) pairs spread over the run, best one included."""
    good = np.flatnonzero(logl > -1e10)         # dynesty stores -inf as -1e300
    good = good[np.argsort(logl[good])]
    pick = good[np.unique(np.linspace(0, len(good) - 1, n).astype(int))] if len(good) else []
    return [(x[i], float(logl[i])) for i in pick]

"""
Priors of the sampled parameters.

    (60.0, 80.0)                      uniform
    Gaussian(73.04, 1.04)             Gaussian
    Gaussian(0.1, 0.05, min=0.0)      Gaussian, truncated

All are normalised to 1 within their limits, so the evidence can be compared
between analyses with different priors.
"""

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, ndtri


@dataclass(frozen=True)
class Gaussian:
    """Gaussian prior, truncated to [min, max] and normalised there."""
    mean:  float
    sigma: float
    min:   float = -math.inf
    max:   float = math.inf

    def __post_init__(self):
        if not (math.isfinite(self.mean) and math.isfinite(self.sigma)
                and self.sigma > 0.0):
            raise ValueError(f"sigma must be > 0, got {self.sigma}")
        if not self.min < self.max:
            raise ValueError(f"min must be < max, got {self.min} and {self.max}")
        if not self.min <= self.mean <= self.max:
            raise ValueError(f"the mean {self.mean} is outside "
                             f"[{self.min}, {self.max}]")

    def ppf(self, u):
        """Value below which there is a fraction u of the probability."""
        lo, hi = (float(ndtr((x - self.mean) / self.sigma))
                  for x in (self.min, self.max))
        x = self.mean + self.sigma * ndtri(lo + u * (hi - lo))
        return min(max(x, self.min), self.max)

    def __str__(self):
        text = f"{self.mean:g} ± {self.sigma:g}"
        if math.isfinite(self.min) or math.isfinite(self.max):
            text += f" in [{self.min:g}, {self.max:g}]"
        return text


def is_prior(value):
    """True for the prior of a sampled parameter, False for a fixed value."""
    return isinstance(value, (tuple, Gaussian))


def limits(prior):
    """(min, max) allowed by the prior; infinite if there is no limit."""
    return (prior.min, prior.max) if isinstance(prior, Gaussian) else tuple(prior)


def extremes(prior):
    """
    Smallest and largest values that can be drawn. They are finite: a double
    precision u in (0, 1) reaches 8.2 sigma.
    """
    if isinstance(prior, Gaussian):
        return prior.ppf(1e-16), prior.ppf(1.0 - 1e-16)
    return tuple(prior)


class Prior:
    """Maps the unit cube to the parameters {name: (min, max) or Gaussian}."""

    def __init__(self, priors):
        self.names  = list(priors)
        self.priors = [priors[p] for p in self.names]
        self._gaussian = [(i, p) for i, p in enumerate(self.priors)
                          if isinstance(p, Gaussian)]
        lo, hi = np.array([(0.0, 1.0) if isinstance(p, Gaussian) else p
                           for p in self.priors], dtype=float).T
        self._min, self._width = lo, hi - lo

    def __call__(self, u):
        x = self._min + u * self._width
        for i, p in self._gaussian:
            x[i] = p.ppf(u[i])
        return x

    def signature(self):
        """What identifies the priors in a checkpoint."""
        return [(n, "gaussian", p.mean, p.sigma, p.min, p.max)
                if isinstance(p, Gaussian) else (n, float(p[0]), float(p[1]))
                for n, p in zip(self.names, self.priors)]

"""
Importance nested sampling with Nautilus (Lange 2023, arXiv:2306.16923).

First Nautilus explores: it draws boundaries around the points with the highest
likelihood, learned by neural networks, until they contain all the posterior.
Then it samples inside these boundaries until the posterior has n_eff effective
samples. log Z and the posterior use only the second part, which is unbiased.

What SERTAO adds: a checkpoint is only continued by the analysis that created
it, and a process killed while it is being written does not damage it.
"""

import json
import os
import time

import numpy as np

from SERTAO.samplers import Result, checkpoint_differences, some_points


class NautilusRun:
    """One run. MCMC._DynestyRun has the same interface."""

    title = "Importance Nested Sampling (nautilus)"
    SAVE  = 60.0        # seconds between checkpoints
    STEP  = 1.0         # seconds between looks at the clock; 0 would never advance

    def __init__(self, log_likelihood, prior_transform, likelihood, prior, options,
                 seed=None):
        """
        log_likelihood, prior_transform : functions that can be sent by name to
                     the workers
        likelihood, prior : what they evaluate
        """
        self._functions  = prior_transform, log_likelihood
        self._likelihood = likelihood
        self._prior      = prior
        self._options    = options
        self._seed       = seed
        self._f_live     = options["f_live"]     # with which it was explored
        self.sampler, self.finished = None, False
        self.stop_text = (f"N_eff > {options['n_eff']:,}, f_live < {options['f_live']:g}"
                          + ("" if options["discard_exploration"] else
                             "   |   with the exploration"))
        self.legend = ("best point so far  |  chi2_eff = -2 ln L  |  f_live: evidence "
                       "still in the live points")

    # ── Checkpoint ────────────────────────────────────────────────

    def restore(self, path):
        """
        Read a checkpoint. Returns the differences with this analysis, which do
        not allow to continue it, or [].
        """
        import h5py
        with h5py.File(path, "r") as f:
            old = json.loads(f.attrs["sertao"])
        old["priors"] = [tuple(p) for p in old["priors"]]
        self._open(path)
        s, o = self.sampler, self._options
        diffs = checkpoint_differences(
            old, self._likelihood, self._prior, {"nlive": o["nlive"]},
            [(self._prior(u), logl) for u, logl in
             some_points(np.concatenate(s.points), np.concatenate(s.log_l))])
        if s.explored:
            self._f_live = old["f_live"]
            if o["f_live"] < old["f_live"]:
                diffs.append(f"f_live: the exploration is finished (f_live = {old['f_live']}) "
                             f"and cannot be refined to {o['f_live']}")
            s.discard_exploration = o["discard_exploration"]
            self.finished = bool(np.all(s.shell_n >= 1) and s.n_eff >= o["n_eff"]
                                 and old["discard_exploration"] == o["discard_exploration"])
        return diffs

    def save(self, path):
        """
        Write the checkpoint in another file and then replace the old one. What
        Nautilus does by itself deletes the old file first, and updates it
        during the run: a process killed at that moment would lose everything.
        """
        import h5py
        new = f"{os.path.splitext(path)[0]}.tmp.h5"
        self.sampler.write(new, overwrite=True)
        with h5py.File(new, "r+") as f:
            f.attrs["sertao"] = json.dumps({
                "priors":   self._prior.signature(),
                "datasets": list(self._likelihood._engine.datasets),
                "nlive":    self._options["nlive"],
                "discard_exploration": self._options["discard_exploration"],
                "f_live":   self._f_live if self.sampler.explored else self._options["f_live"]})
        os.replace(new, path)

    def _open(self, path=None, workers=None):
        from nautilus import Sampler
        self.sampler = Sampler(*self._functions, n_dim=len(self._prior.names),
                               n_live=self._options["nlive"], pool=workers, seed=self._seed,
                               filepath=path, resume=True)
        self.sampler.filepath = None             # only save() writes

    # ── Run ───────────────────────────────────────────────────────

    def run(self, path, workers=None, n_workers=1, out=None, interval=30.0):
        """Until the end, saving the state in `path` and writing a table in `out`."""
        if self.sampler is None:
            self._open(None, workers)
        elif workers is not None:
            self._open(path, workers)
        s, o  = self.sampler, self._options
        if s.explored:
            s.discard_exploration = o["discard_exploration"]
        table = _Table(self._prior, out, interval) if out is not None else None
        saved, done = -np.inf, False
        while not done:
            done = s.run(f_live=o["f_live"], n_eff=o["n_eff"], timeout=self.STEP,
                         discard_exploration=o["discard_exploration"])
            if s.n_like >= 50 * o["nlive"] and not any(np.any(l > -np.inf) for l in s.log_l):
                raise RuntimeError(f"no point has a solution, among {s.n_like:,} of the prior. "
                                   "Use --debug to see which dataset rejects them")
            if done or time.monotonic() - saved >= self.SAVE:
                self.save(path)
                saved = time.monotonic()
            if table is not None:
                table.row(s, last=done)

    # ── Result ────────────────────────────────────────────────────

    @property
    def raw(self):
        return self.sampler

    def result(self):
        s = self.sampler
        x, logw, logl = s.posterior()
        # They come sorted by shell. GetDist would see it as a correlation
        # between neighbours, as in a Markov chain, and reduce N_eff.
        i = np.random.default_rng(0).permutation(len(x))
        return Result(samples=x[i], weights=np.exp(logw[i]), loglikes=logl[i],
                      logZ=float(s.log_z), logZerr=float(s.n_eff)**-0.5,
                      calls=int(s.n_like), n_eff=float(s.n_eff))

    @staticmethod
    def combine(results):
        """
        (logZ, error) of independent runs. The error of each one is only
        statistical, so that of the mean is not below the scatter of the runs.
        """
        logZ  = np.array([r.logZ for r in results])
        n_eff = np.array([r.n_eff for r in results])
        mean  = logZ.max() + np.log(np.average(np.exp(logZ - logZ.max()), weights=n_eff))
        error = n_eff.sum()**-0.5
        if len(results) > 1:
            error = max(error, logZ.std(ddof=1) / len(results)**0.5)
        return float(mean), float(error)


class _Table:
    """Rows with the state of the run and the best point found."""

    WIDTH = 9

    def __init__(self, prior, out, interval):
        self._prior, self._out, self._interval = prior, out, interval
        self._printed = None

    def row(self, sampler, last=False):
        now = time.monotonic()
        if self._printed is None:
            names = "  ".join(f"{n[:self.WIDTH]:>{self.WIDTH}}" for n in self._prior.names)
            head  = (f"{'phase':>8}  {'calls':>9}  {names}  {'chi2_eff':>9}  {'logZ':>9}  "
                     f"{'f_live':>6}  {'N_eff':>6}")
            self._write("-" * len(head), head, "-" * len(head))
        elif not last and now - self._printed < self._interval:
            return
        self._printed = now
        shell = max(range(len(sampler.log_l)),
                    key=lambda i: np.max(sampler.log_l[i], initial=-np.inf))
        best  = int(np.argmax(sampler.log_l[shell]))
        x     = self._prior(sampler.points[shell][best].copy())
        row   = f"{'sample' if sampler.explored else 'explore':>8}  {sampler.n_like:>9,}  "
        row  += "  ".join(f"{v:>{self.WIDTH}.4f}" for v in x)
        row  += f"  {-2 * sampler.log_l[shell][best]:>9.3f}  "
        logZ  = sampler.log_z                    # None when the exploration has just ended
        row  += f"{'-':>9}  " if logZ is None else f"{logZ:>9.4f}  "
        row  += (f"{'-':>6}" if sampler.explored else f"{sampler.f_live:>6.3f}")
        self._write(row + f"  {sampler.n_eff:>6.0f}")

    def _write(self, *lines):
        self._out.write("\n".join(lines) + "\n")
        self._out.flush()

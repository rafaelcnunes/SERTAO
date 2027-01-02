# SERTAO
**System for Estimation of Cosmological paRameTers and Analysis of Observables**

<p align="center">
  <img src="docs/logo.png" width="380">
</p>

SERTAO is a Python framework for Bayesian estimation of cosmological parameters from observational data. It uses nested sampling, with [dynesty](https://github.com/joshspeagle/dynesty) or [Nautilus](https://github.com/johannesulf/nautilus), and is designed to be simple: the user describes the analysis in a YAML file and SERTAO handles everything else: likelihood evaluation, sampling, checkpointing, and output.

**📘 [User manual (PDF)](docs/Guia_SERTAO.pdf)**

---

## Quick Start

```bash
# Install
pip install -e .

# Run a standard ΛCDM analysis
python run.py configs/LCDM.yaml

# The same run, shared by 8 processes
python run.py configs/LCDM.yaml --pool 8

# With the other sampler, Nautilus
python run.py configs/LCDM.yaml --pool 8 --sampler nautilus

# Verify that all likelihoods are working
python tests/test_likelihoods.py
```

---

## Requirements

- Python ≥ 3.9
- numpy, scipy, matplotlib, pandas, h5py, dynesty ≥ 3.0, getdist, pyyaml
- nautilus-sampler ≥ 1.0.6 (only used by `--sampler nautilus`)
- mpi4py, with an MPI library in the system (only used by `mpirun`)
- numba (optional: makes the scalar field ~5 times faster)
- classy (optional: only for `HybridCosmology` and some validation tests)

```bash
pip install numpy scipy matplotlib pandas h5py "dynesty>=3.0" "nautilus-sampler>=1.0.6" getdist pyyaml mpi4py numba
```

---

## Configuration File

One YAML file describes one analysis:

```yaml
name: LCDM_pantheon_plus           # root of the output files
model: LCDM                        # module in theory_models/
datasets: [Pantheon+, BAO_DESI_DR2, BBN]

params:                            # EVERY parameter of the analysis
  H0:         [40, 90]             # [min, max]: sampled, uniform prior
  Omega_cdm:  [0.10, 0.50]
  Omega_b:    [0.02, 0.08]
  Omega_k:    0.0                  # number: fixed. 0 = flat universe
  sum_m:      0.06
  nu_masses:  single               # one massive neutrino
  Neff:       3.044
  M_B:        [-21, -18]           # needed by Pantheon+

sampler: {nlive: 300, dlogz: 0.1, method: rwalk}  # optional (default values shown)
output: chains/                    # optional
compress_sne: true                 # optional
```

The sampler is explained [below](#choosing-the-sampler).

`compress_sne` evaluates Pantheon+ and DES-Dovekie from the distances at 60 redshifts instead of the full covariance matrix, with an error below 0.005 in χ². It assumes that the distance modulus is smooth. At the end of a run SERTAO compares both at the best fit and warns if they differ; in that case set `compress_sne: false`.

Nothing is assumed silently. A missing or unused parameter, a misspelled entry or datasets that count the same data twice stop the run with a message that says what to change.

Every analysis needs `H0`, `Omega_cdm`, `Omega_b`, `Omega_k`, `sum_m` (eV), `nu_masses` and `Neff`, plus the parameters of the model and of the datasets:

| Dataset | Extra parameter | Example in `configs/examples/` |
|---|---|---|
| `BAO_DESI_DR2`, `BAO_DESI_DR1`, `BBN` | — | `bao_desi.yaml` |
| `BAO_2D` | — | `bao_2d.yaml` |
| `CC` | — | `cc.yaml` |
| `CMB θ*` | — | `cmb.yaml` |
| `CMB_PR4_ACT_SPT`, `CMB_PR4` | — | `cmb_pr4_act_spt.yaml` |
| `f` | — | `growth_rate.yaml` |
| `RSD` | `sigma8` | `rsd.yaml` |
| `FS_DESI` | `sigma8` | `fs_desi.yaml` |
| `Pantheon+` | `M_B` | `pantheon_plus.yaml` |
| `Pantheon+SHOES` | `M_B` | `pantheon_plus_shoes.yaml` |
| `Union3` | `Mcal` | `union3.yaml` |
| `DES_Dovekie` | — | `des_dovekie.yaml` |

Four options work with any model and dataset:

| Option | In `params:` | Example in `configs/examples/` |
|---|---|---|
| Curvature | `Omega_k: [-0.3, 0.3]` | `curvature.yaml` |
| Gaussian prior | `H0: {mean: 73.0, sigma: 1.0}`, with optional `min` and `max` | `gaussian_prior.yaml` |
| Neutrino masses | `nu_masses:` `single`, `degenerate`, `normal` or `inverted` | `neutrino_ordering.yaml` |
| Nautilus | `sampler: {name: nautilus}`, outside `params:` | `nautilus.yaml` |

`single` is one massive and two massless neutrinos, `degenerate` three equal masses, and `normal` and `inverted` use the measured mass splittings, which require `sum_m` above 0.059 and 0.099 eV. Truncated priors are normalised, so log Z can be compared between analyses.

> **Files written for an earlier version** need two new lines in `params:`, `Omega_k: 0.0` and `nu_masses: single` (`degenerate` for `LCDM_neutrinos`). They reproduce the previous results.

The complete configuration, with the code version, is saved with the chains as `<name>.config.yaml` and can be run again.

---

## Choosing the Sampler

Both samplers give the posterior and the evidence, accept any model and dataset, and write the same files. Choose in the YAML file or, for any file, with `--sampler`:

```yaml
sampler: {name: dynesty, nlive: 300, dlogz: 0.1, method: rwalk}    # the default
sampler: {name: nautilus, nlive: 2000, n_eff: 10000}
```

```bash
python run.py configs/LCDM.yaml --pool 8 --sampler nautilus
```

| | `dynesty` (default) | `nautilus` |
|---|---|---|
| Method | nested sampling | importance nested sampling with neural networks |
| Effective samples of one run | ~1,500 | 10,000 (`n_eff`) |
| Error of log Z of one run | 0.2–0.3 | 0.01 |
| Time | the shortest | 2–5 times longer |
| Nine cases of DESI DR2, one run each | within 0.39σ of the paper | within 0.06σ |
| Use it for | quick runs, tests, one sampled parameter | results to be published, evidences, long tails (w0wa) |

With `dynesty`, `method` is `rwalk` or `unif`. In a few dimensions `unif` needs ~3 times fewer likelihood evaluations; above ~8 parameters use `rwalk`.

With `nautilus`, the run stops when the posterior has `n_eff` effective samples (this is not the N_eff of the neutrinos). Do not use less than 1000 live points for results. There are two more options, `f_live: 0.01` and `discard_exploration: true`: the points of its first phase are not used, because they can bias log Z (by −0.04, three times its error, in a test with 500 live points and an exact answer). A finished run can be continued with a larger `n_eff`.

If `--sampler` is not the sampler of the file, the options in the file are not used, and the others have their default values.

---

## Available Models

| Model | Parameters | Configuration |
|---|---|---|
| `LCDM` | — | `configs/LCDM.yaml` |
| `LCDM_neutrinos` | `sum_m` free; `Neff` optional | `configs/LCDM_neutrinos.yaml` |
| `wCDM` | `w0` | `configs/wCDM.yaml` |
| `w0waCDM` | `w0`, `wa` (CPL) | `configs/w0waCDM.yaml` |
| `scalar_field_run` | `lambda_phi`, `n_pot` (quintessence, V ∝ φⁿ) | `configs/scalar_field_run.yaml` |

`python run.py --model LCDM` is a shortcut for `python run.py configs/LCDM.yaml`.

### Adding a new model

The model file has only the physics. Create `theory_models/my_model.py`:

```python
import numpy as np
from SERTAO.neutrinos import light_species

# Parameters of the model, with default priors
PRIORS = {
    'H0':        (40.0, 90.0),
    'Omega_cdm': (0.10, 0.50),
    'Omega_b':   (0.02, 0.08),
    'w0':        (-3.0, 1.0),
}

def H_model(z, p):
    Omega_m = p['Omega_cdm'] + p['Omega_b']
    light, light0 = light_species(z, p)      # photons + neutrinos
    Omega_k  = p.get('Omega_k', 0.0)
    Omega_DE = 1.0 - Omega_m - Omega_k - light0
    H2 = (Omega_m * (1+z)**3 + Omega_k * (1+z)**2 + light
          + Omega_DE * (1+z)**(3 * (1 + p['w0'])))
    return p['H0'] * np.sqrt(np.where(H2 > 0.0, H2, np.nan))
```

`Omega_m` is cold dark matter + baryons. `light_species` adds photons and neutrinos, with the masses given by `sum_m` and `nu_masses`, and is required by BAO, `FS_DESI` and the CMB datasets: the sound horizon is integrated from H(z), including its early expansion. SERTAO refuses a model without radiation if one of these datasets is used, and a model that ignores `Omega_k` if it is not zero: the distances are curved by the library, but H(z) is the responsibility of the model. `H_model` may return `nan` where the model has no solution, and an optional `pre_check(p)` rejects a point before the likelihood when it returns `False`.

Then create `configs/my_model.yaml` with all its parameters and run it:

```bash
python run.py configs/my_model.yaml
```

### Scalar field

`SERTAO/scalar_field.py` solves the Klein-Gordon equation of a thawing quintessence field with matter, photons, neutrinos and curvature. Available potentials: `ExponentialPotential(lam)`, `PowerLawPotential(n, lam)` and `PNGBPotential(f, lam)`, where `lam` = |V'/V| is the initial slope in reduced Planck units.

```python
from SERTAO.scalar_field import PNGBPotential, Quintessence

q = Quintessence(PNGBPotential(f=0.5, lam=0.5),
                 {'H0': 67.4, 'Omega_cdm': 0.264, 'Omega_b': 0.049})
q.H(0.5), q.w_phi(0.5), q.Omega_phi(0.5)
```

The amplitude of the potential is fixed by H(z=0) = H0, so it is not a free parameter. Steep potentials may have no solution: `Quintessence` raises `ValueError` and the sampler rejects the point (about 17% of the default prior volume of `scalar_field_run`, which is included in log Z).

---

## Implemented Likelihoods

| Name | Description |
|---|---|
| `BAO_DESI_DR2` | Baryon Acoustic Oscillations — DESI DR2 (arXiv:2503.14738) |
| `BAO_DESI_DR1` | Baryon Acoustic Oscillations — DESI DR1 (arXiv:2404.03002); do not combine with DR2 |
| `BAO_2D` | Angular BAO (2D) |
| `Pantheon+` | Type Ia Supernovae — Pantheon+ |
| `Pantheon+SHOES` | Pantheon+ calibrated with SH0ES Cepheid anchor |
| `Union3` | Type Ia Supernovae — Union 3.0 |
| `DES_Dovekie`| Type Ia Supernovae Dark Energy Survey Supernova Program |
| `BBN` | Gaussian prior ω_b = 0.02237 ± 0.00015: the Planck 2018 value (arXiv:1807.06209, Table 2), not a measurement of primordial abundances |
| `CMB θ*` | Compressed CMB likelihood (R, l_a, ω_b), with r_s(z*) computed for each cosmology. Derived with Σm_ν = 0.06 eV: do not use it to constrain Σm_ν |
| `CMB_PR4_ACT_SPT` | Planck PR4 + ACT DR6 + SPT-3G D1 as a prior on (θ*, ω_b, ω_bc) that does not assume a late-time cosmology (arXiv:2611.33334): use it for Σm_ν, curvature and dark energy. It assumes N_eff = 3.044 and has no information on σ8 |
| `CMB_PR4` | The same with Planck PR4 alone. Only one CMB dataset can be used at a time |
| `CC` | Cosmic Chronometers|
| `RSD` | Redshift-Space Distortions |
| `f` | Linear growth rate f(z) |
| `FS_DESI` | Full-Shape + reconstructed BAO, ShapeFit compression — DESI DR1; do not combine with `BAO_DESI_DR1` or `BAO_DESI_DR2` |

---

## Project Structure

```
SERTAO/
├── run.py                    # Entry point — runs any model
│
├── configs/                  # One YAML per model
│   └── examples/             # One YAML per dataset and per option
│
├── theory_models/            # Cosmological models: H(z) and default priors
│   ├── LCDM.py
│   ├── LCDM_neutrinos.py
│   ├── wCDM.py
│   ├── w0waCDM.py
│   └── scalar_field_run.py
│
├── SERTAO/                   # Core library 
│   ├── config.py
│   ├── engine.py
│   ├── cosmology.py
│   ├── neutrinos.py
│   ├── priors.py
│   ├── MCMC.py
│   ├── scalar_field.py
│   └── hybrid_cosmology.py
│
├── likelihoods/              # Likelihood functions
├── data/                     # Observational data, one folder per dataset
│
├── tests/                    # Automated tests
│   ├── test_likelihoods.py   # every likelihood
│   ├── test_physics.py       # against CLASS, exact solutions and published results
│   ├── test_config.py        # YAML files
│   ├── test_resume.py        # checkpoints
│   └── test_nautilus.py      # the sampler Nautilus
│
├── validation/               # Comparison with published results and with Cobaya + CLASS
├── plot_examples/            # Example figures: chains, distances and data
├── docs/                     # Manual
├── CITATION.cff              # How to cite the code
└── chains/                   # Output chains (auto-created)
```

---

## Output

Results are saved in `chains/` in [GetDist](https://github.com/cmbant/getdist) format:

```
chains/LCDM_1.txt          # weight | -logL | parameters | derived parameters
chains/LCDM.paramnames     # parameter names and LaTeX labels
chains/LCDM.ranges         # prior ranges
chains/LCDM_logZ.txt       # Bayesian evidence  log Z ± σ_Z
chains/LCDM.config.yaml    # configuration and code version used
```

Derived parameters are added to the chains, ready to be plotted:

| Name | Meaning | Included when |
|---|---|---|
| `Omega_m` | Ω_cdm + Ω_b, without neutrinos | always |
| `omega_b` | Ω_b h² | always |
| `S8` | σ8 (Ω_m/0.3)^0.5 | `sigma8` is sampled |
| `rd` | sound horizon at the drag epoch, in Mpc | BAO, `FS_DESI` or a CMB dataset is used |

---

## Running Options

```bash
python run.py configs/LCDM.yaml                        # standard run
python run.py configs/LCDM.yaml --nlive 500            # more live points (higher accuracy)
python run.py configs/LCDM.yaml --output my_results/   # custom output directory
python run.py configs/LCDM.yaml --no-resume            # start fresh (ignore checkpoint)
python run.py configs/LCDM.yaml --pool 8               # 8 processes share one run
python run.py configs/LCDM.yaml --sampler nautilus     # Nautilus instead of dynesty
mpirun -np 4 python run.py configs/LCDM.yaml           # 4 independent runs
```

`--pool` makes one run finish sooner. `mpirun` makes several complete runs with separate chains: it does not finish sooner, but tests convergence and reduces the error of log Z. The evidence and the best fit reported are those of all runs combined. Each process uses one BLAS thread unless `OMP_NUM_THREADS` is set.

Runs are automatically resumed from the last checkpoint if interrupted. The number of processes may change when resuming with `--pool`. A checkpoint is only used by the analysis that created it: if the priors, datasets, sampler, `nlive`, `method`, model, data or code changed, the run stops and says what is different, without touching any file. Use `--no-resume` to start over, or a new `name` or `--output` to keep both.

With dynesty, the terminal displays a live table updated every 30 seconds:

```
  iter     H0  Omega_cdm  Omega_b  chi2_eff    logZ  DlogZ    calls
------------------------------------------------------------------------
   312   67.41     0.2638   0.0493     23.87  -12.44  0.821    6,240
   512   67.89     0.2612   0.0491     22.14  -12.41  0.621   11,264
```

---

## Testing

Run the full test suite to verify that all likelihoods are working correctly:

```bash
python tests/test_likelihoods.py       # clean output
python tests/test_likelihoods.py -v    # verbose (shows values)
python tests/test_physics.py           # physics validation (CLASS tests skipped if classy is missing)
python tests/test_resume.py            # checkpoints
python tests/test_nautilus.py          # Nautilus: exact results, checkpoints and processes, ~5 min
python tests/test_config.py            # YAML configuration
```

or all of them with `python -m pytest tests`.

Expected output:

```
=================================================================
  SERTAO -- likelihood test suite
=================================================================

  PASS  BBN / fiducial logL
  PASS  BBN / parameter sensitivity
  PASS  BAO_DESI_DR2 / fiducial logL
  PASS  BAO_DESI_DR2 / sensitivity
  PASS  CMBTheta / fiducial logL
  PASS  RSD / fiducial logL
  ...
  PASS  Engine / BBN + BAO_DESI_DR2

  Results: 37 passed  0 failed  0 skipped  / 37 total
=================================================================
```

### Validation against published results

```bash
python validation/desi_dr2.py                  # Table V of arXiv:2503.14738, ~10 min
python validation/desi_dr2.py --sampler nautilus
python validation/w0wa_grid.py                 # w0waCDM on a grid, ~15 s
python validation/cmb_acoustic.py              # CMB_PR4_ACT_SPT + DESI DR2 on a grid, ~10 s
python validation/compare_cobaya.py PACKAGES   # needs cobaya and classy
```

See [validation/README.md](validation/README.md) for the results.

---

## HybridCosmology (CLASS interface)

The `HybridCosmology` module connects SERTAO to the [CLASS](https://github.com/lesgourg/class_public) Boltzmann solver, providing access to the matter power spectrum P(k, z), transfer function T(k, z), and other perturbation-level quantities. It inherits from `GenericCosmology` and is meant for calculations and figures; `run.py` does not use it.

CLASS does not know the function H(z) given to `HybridCosmology`: it solves the cosmology described by `class_params`, ΛCDM by default. For another model give the equivalent parameters, e.g. `{'Omega_Lambda': 0, 'w0_fld': -0.9, 'wa_fld': 0}`. A warning is issued if the two backgrounds differ by more than 0.5% at z ≤ 5.

---

## 📘 Manual

Full documentation is available in the user manual:

[📄 Download the SERTAO Manual (PDF)](docs/Guia_SERTAO.pdf)

---

## Citation

If you use SERTAO, cite this repository (see [CITATION.cff](CITATION.cff)), the paper of the sampler ([dynesty](https://arxiv.org/abs/1904.02180) or [Nautilus](https://arxiv.org/abs/2306.16923)) and the papers of the data used.

---

## License

The code is distributed under the [MIT License](LICENSE). The files in `data/` were produced by the respective collaborations and are not covered by it: cite the original papers when you use them.

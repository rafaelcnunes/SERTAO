# SERTAO
**System for Estimation of Cosmological paRameTers and Analysis of Observables**

<p align="center">
  <img src="docs/logo.png" width="380">
</p>

SERTAO is a Python framework for Bayesian estimation of cosmological parameters from observational data. It uses nested sampling and is designed to be simple: the user defines a cosmological model and SERTAO handles everything else: likelihood evaluation, sampling, checkpointing, and output.

---

## Quick Start

```bash
# Install
pip install -e .

# Run a standard ΛCDM analysis
python run.py --model LCDM

# Run with MPI (4 independent chains)
mpirun -np 4 python run.py --model LCDM

# Verify that all likelihoods are working
python test_likelihoods.py
```

---

## Requirements

- Python ≥ 3.9
- numpy, scipy, matplotlib, pandas, dynesty, mpi4py

```bash
pip install numpy scipy matplotlib pandas dynesty mpi4py
```

---

## Available Models

Ready-to-use models are in `theory_models/`. To run any of them:

```bash
python run.py --model LCDM               # flat ΛCDM
python run.py --model LCDM_neutrinos     # ΛCDM + massive neutrinos + optional Neff
python run.py --model wCDM               # constant dark energy equation of state
python run.py --model w0waCDM            # CPL parametrisation (w0, wa)
python run.py --model scalar_field_run   # quintessence, V ∝ φⁿ
```

### Adding a new model

Create `theory_models/my_model.py` with three elements:

```python
import numpy as np
from SERTAO.neutrinos import light_species

DATASETS      = ['Pantheon+', 'BAO_DESI_DR2', 'BBN']
ANALYSIS_NAME = "my_model"

PRIORS = {
    'H0':        (40.0, 90.0),
    'Omega_cdm': (0.10, 0.50),
    'Omega_b':   (0.02, 0.06),
    'M_B':       (-21.0, -18.0),   # nuisance for Pantheon+
}

def H_model(z, p):
    H0      = p['H0']
    Omega_m = p['Omega_cdm'] + p['Omega_b']
    light, light0 = light_species(z, p)      # photons + neutrinos
    Omega_L = 1.0 - Omega_m - light0
    H2 = Omega_m * (1+z)**3 + light + Omega_L
    return H0 * np.sqrt(np.where(H2 > 0.0, H2, np.nan))
```

`Omega_m` is cold dark matter + baryons. `light_species` adds photons and neutrinos (default: one species with 0.06 eV, N_eff = 3.044) and must be included whenever `CMB θ*` is used. To change the fixed values, define `FIXED_PARAMS = {'sum_m': ..., 'Neff': ...}` in the model.

Optional: `NLIVE`, and `pre_check(p)`, which rejects a point before the likelihood when it returns `False`. `H_model` may also return `nan` where the model has no solution.

Then run:

```bash
python run.py --model my_model
```

### Scalar field

`SERTAO/scalar_field.py` solves the Klein-Gordon equation of a thawing quintessence field with matter, photons and neutrinos. Available potentials: `ExponentialPotential(lam)`, `PowerLawPotential(n, lam)` and `PNGBPotential(f, lam)`, where `lam` = |V'/V| is the initial slope in reduced Planck units.

```python
from SERTAO.scalar_field import PNGBPotential, Quintessence

q = Quintessence(PNGBPotential(f=0.5, lam=0.5),
                 {'H0': 67.4, 'Omega_cdm': 0.264, 'Omega_b': 0.049})
q.H(0.5), q.w_phi(0.5), q.Omega_phi(0.5)
```

The amplitude of the potential is fixed by flatness, so it is not a free parameter. Steep potentials may have no solution: `Quintessence` raises `ValueError` and the sampler rejects the point (about 17% of the default prior volume of `scalar_field_run`, which is included in log Z).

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
| `BBN` | Primordial nucleosynthesis prior|
| `CMB θ*` | Compressed CMB likelihood (R, l_a, ω_b), with r_s(z*) computed for each cosmology. Derived with Σm_ν = 0.06 eV: do not use it to constrain Σm_ν |
| `CC` | Cosmic Chronometers|
| `RSD` | Redshift-Space Distortions |
| `f` | Linear growth rate f(z) |
| `FS_DESI` | Full-Shape + reconstructed BAO, ShapeFit compression — DESI DR1; do not combine with `BAO_DESI_DR1` or `BAO_DESI_DR2` |

---

## Project Structure

```
SERTAO/
├── run.py                    # Entry point — runs any model
├── test_likelihoods.py       # Likelihood test suite
├── test_physics.py           # Validation against CLASS, exact solutions and published results
├── test_resume.py            # Checkpoint / resume tests
│
├── theory_models/            # Cosmological models 
│   ├── LCDM.py
│   ├── LCDM_neutrinos.py
│   ├── wCDM.py
│   ├── w0waCDM.py
│   └── scalar_field_run.py
│
├── SERTAO/                   # Core library 
│   ├── engine.py
│   ├── cosmology.py
│   ├── neutrinos.py
│   ├── MCMC.py
│   ├── scalar_field.py
│   └── hybrid_cosmology.py
│
├── likelihoods/              # Likelihood functions 
├── data/                     # Observational data files
└── chains/                   # Output chains (auto-created)
```

---

## Output

Results are saved in `chains/` in [GetDist](https://github.com/cmbant/getdist) format:

```
chains/LCDM_1.txt          # weight | -logL | parameters
chains/LCDM.paramnames     # parameter names and LaTeX labels
chains/LCDM.ranges         # prior ranges
chains/LCDM_logZ.txt       # Bayesian evidence  log Z ± σ_Z
```

---

## Running Options

```bash
python run.py --model LCDM                        # standard run
python run.py --model LCDM --nlive 500            # more live points (higher accuracy)
python run.py --model LCDM --output my_results/   # custom output directory
python run.py --model LCDM --no-resume            # start fresh (ignore checkpoint)
mpirun -np 4 python run.py --model LCDM           # 4 parallel chains (recommended)
```

Runs are automatically resumed from the last checkpoint if interrupted. A checkpoint is only used by the analysis that created it: if the priors, datasets, `nlive`, model, data or code changed, the run stops and says what is different, without touching any file. Use `--no-resume` to start over, or a new `ANALYSIS_NAME` or `--output` to keep both.

The terminal displays a live table updated every 30 seconds:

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
python test_likelihoods.py       # clean output
python test_likelihoods.py -v    # verbose (shows values)
python test_physics.py           # physics validation (CLASS tests skipped if classy is missing)
python test_resume.py            # checkpoints
```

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

---

## HybridCosmology (CLASS interface)

The `HybridCosmology` module connects SERTAO to the [CLASS](https://github.com/lesgourg/class_public) Boltzmann solver, providing access to the matter power spectrum P(k, z), transfer function T(k, z), and other perturbation-level quantities. It inherits from `GenericCosmology` and is fully compatible with all likelihoods.

---

## 📘 Manual

Full documentation is available in the user manual:

[📄 Download the SERTAO Manual (PDF)](docs/Guia_SERTAO.pdf)

---


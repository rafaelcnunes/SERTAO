# Validation

| Script | What it does | Time |
|---|---|---|
| `desi_dr2.py` | Runs SERTAO on nine cases of Table V of the DESI DR2 paper ([arXiv:2503.14738](https://arxiv.org/abs/2503.14738)), with dynesty or with `--sampler nautilus` | ~10 min |
| `samplers.py` | The same analysis with dynesty and with Nautilus, for six files of `configs/` | ~10 min |
| `w0wa_grid.py` | w0waCDM with BAO, alone and with Pantheon+, on a grid, without a sampler | ~15 s |
| `cmb_acoustic.py` | The priors of `CMB_PR4_ACT_SPT` and `CMB_PR4` with DESI DR2 on a grid, against [arXiv:2611.33334](https://arxiv.org/abs/2611.33334) | ~10 s |
| `compare_cobaya.py` | r_d and χ² against Cobaya + CLASS at fixed cosmologies | ~1 min |

The first four need no extra package. `compare_cobaya.py` needs `cobaya`, `classy` and the data that `cobaya-install` downloads (see the top of the file).

## DESI DR2, published and reproduced

Priors of the paper: uniform in Ωm, h·r_d, Ωk, w0 and wa, with w0 + wa < 0. Here Ωm includes neutrinos, and BBN is ω_b = 0.02218 ± 0.00055, which is not the *Planck* value of the `BBN` dataset. Means and 68% limits of one run, with 500 live points with dynesty and 2000 with Nautilus:

| Model, data | Parameter | DESI DR2 | dynesty | Nautilus |
|---|---|---|---|---|
| ΛCDM, BAO | Ωm | 0.2975 ± 0.0086 | 0.2975 ± 0.0086 | 0.2977 ± 0.0086 |
| | h·r_d [Mpc] | 101.54 ± 0.73 | 101.50 ± 0.72 | 101.5 ± 0.73 |
| ΛCDM, BAO + BBN | Ωm | 0.2977 ± 0.0086 | 0.2979 ± 0.0085 | 0.2978 ± 0.0085 |
| | H0 | 68.51 ± 0.58 | 68.53 ± 0.59 | 68.53 ± 0.59 |
| ΛCDM + Ωk, BAO | Ωm | 0.293 ± 0.012 | 0.292 ± 0.012 | 0.293 ± 0.012 |
| | Ωk | 0.025 ± 0.041 | 0.028 ± 0.042 | 0.025 ± 0.041 |
| wCDM, BAO | Ωm | 0.2969 ± 0.0089 | 0.2970 ± 0.0094 | 0.2969 ± 0.0089 |
| | w | −0.916 ± 0.078 | −0.919 ± 0.081 | −0.916 ± 0.078 |
| wCDM, BAO + Pantheon+ | Ωm | 0.2976 ± 0.0087 | 0.2971 ± 0.0086 | 0.2974 ± 0.0085 |
| | w | −0.914 ± 0.040 | −0.912 ± 0.040 | −0.913 ± 0.040 |
| wCDM, BAO + Union3 | Ωm | 0.2973 ± 0.0091 | 0.2974 ± 0.0085 | 0.2974 ± 0.0090 |
| | w | −0.866 ± 0.052 | −0.866 ± 0.050 | −0.866 ± 0.050 |
| w0waCDM, BAO | Ωm | 0.352 +0.041 −0.018 | 0.359 +0.036 −0.018 | 0.353 +0.040 −0.020 |
| | w0 | −0.48 +0.35 −0.17 | −0.42 +0.30 −0.15 | −0.47 +0.34 −0.17 |
| | wa | < −1.34 | < −1.57 | < −1.33 |
| w0waCDM, BAO + Pantheon+ | Ωm | 0.298 +0.025 −0.011 | 0.305 +0.018 −0.012 | 0.299 +0.024 −0.011 |
| | w0 | −0.888 +0.055 −0.064 | −0.881 +0.055 −0.064 | −0.888 +0.055 −0.064 |
| | wa | −0.17 ± 0.46 | −0.28 ± 0.41 | −0.17 ± 0.46 |
| w0waCDM, BAO + Union3 | Ωm | 0.328 +0.019 −0.014 | 0.328 +0.019 −0.015 | 0.329 +0.020 −0.014 |
| | w0 | −0.70 ± 0.11 | −0.70 ± 0.11 | −0.70 ± 0.11 |
| | wa | −0.99 ± 0.57 | −0.98 ± 0.57 | −1.00 ± 0.56 |

**Nautilus differs from the paper by at most 0.06σ.** Three more runs of w0waCDM with BAO, alone and with Pantheon+, gave the same. With dynesty the largest differences, up to 0.39σ, are in w0waCDM with BAO, alone and with Pantheon+. They are sampling noise: on a grid (`w0wa_grid.py`), the same posteriors agree with the paper within 0.04σ.

| Data | Parameter | DESI DR2 | Grid |
|---|---|---|---|
| BAO | Ωm | 0.352 | 0.353 |
| | w0 | −0.48 | −0.47 |
| | wa | < −1.34 | < −1.35 |
| BAO + Pantheon+ | Ωm | 0.298 | 0.298 |
| | w0 | −0.888 | −0.888 |
| | wa | −0.17 ± 0.46 | −0.16 ± 0.46 |

**With dynesty, a single run of w0waCDM can be off by 0.3–0.4σ.** These posteriors have long tails cut by the prior, and some runs undersample them. With BAO + Pantheon+, five runs with 250 to 500 live points gave Ωm between 0.297 and 0.305. For results to be published, use Nautilus, or combine several runs with `mpirun`.

## The two samplers

`samplers.py` runs the same files with dynesty (500 live points) and Nautilus (defaults). The last column is the largest difference of a parameter, in units of its error:

| File in `configs/` | Sampled parameters | log Z, dynesty | log Z, Nautilus | Largest difference |
|---|---|---|---|---|
| `LCDM` | 3 | −838.20 ± 0.17 | −838.379 ± 0.010 | 0.02σ |
| `LCDM_neutrinos` | 4 | −26.96 ± 0.22 | −26.790 ± 0.010 | 0.05σ |
| `scalar_field_run` | 5 | −15.51 ± 0.17 | −15.822 ± 0.010 | 0.07σ |
| `examples/curvature` | 4 | −25.52 ± 0.24 | −25.384 ± 0.010 | 0.05σ |
| `examples/rsd` | 4 | −22.49 ± 0.19 | −22.499 ± 0.010 | 0.02σ |
| `examples/fs_desi` | 4 | −24.40 ± 0.18 | −24.320 ± 0.010 | 0.05σ |

The effective samples of one run were 2,300 to 2,700 with dynesty and 10,000 with Nautilus, which took 1.2 to 1.9 times longer. The largest difference in log Z, in `scalar_field_run`, is a fluctuation of dynesty: four more runs gave −15.85 ± 0.09 together, and two of Nautilus −15.820 ± 0.007. `tests/test_nautilus.py` compares the evidence and the posterior of Nautilus with exact values.

## Acoustic priors of the CMB

w0waCDM with `CMB_PR4_ACT_SPT` (Planck PR4 + ACT DR6 + SPT-3G D1) and DESI DR2, with the priors of [arXiv:2611.33334](https://arxiv.org/abs/2611.33334), integrated on a grid:

| Parameter | Published | Grid | Difference |
|---|---|---|---|
| w0 | −0.491 +0.208 −0.242 | −0.515 +0.215 −0.235 | 0.11σ |
| wa | −1.465 +0.561 −0.721 | −1.392 +0.592 −0.608 | 0.11σ |

In ΛCDM with three equal neutrino masses, the grid gives Σm_ν < 0.123 eV (95%), and a run of `configs/examples/cmb_pr4_act_spt.yaml` gives 0.124 eV. With `CMB_PR4`, the grid gives 0.135 eV.

θ* agrees with CLASS to 3 × 10⁻⁵, 0.15 of its error, for ω_b and ω_bc near the data, 2 < N_eff < 4.5 and Σm_ν up to 0.6 eV.

## Cobaya + CLASS

Largest differences over eight cosmologies, which include (w0, wa) = (−0.45, −1.7) and Ωk = ±0.05, with Cobaya 3.6.2 and CLASS 3.4.1:

| Quantity | Difference |
|---|---|
| r_d | 2 × 10⁻⁵ (relative) |
| χ² of DESI DR2 BAO | 0.03 |
| χ² of Union3 | 0.001 |
| χ² of DES-Dovekie, up to a constant | 0.003 |
| χ² of Pantheon+ | 0.002 |

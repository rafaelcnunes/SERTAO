# Observational data

One folder per dataset. They were produced by the works below: please cite them when using the data.

| Folder | Dataset in `datasets:` | Content | Reference |
|---|---|---|---|
| `BAO_DESI/` | `BAO_DESI_DR1`, `BAO_DESI_DR2` | DV/rd, DM/rd and DH/rd, with their covariance | [arXiv:2404.03002](https://arxiv.org/abs/2404.03002), [arXiv:2503.14738](https://arxiv.org/abs/2503.14738) |
| `FS_DESI_DR1/` | `FS_DESI` | ShapeFit + reconstructed BAO of the six tracers | [arXiv:2411.12022](https://arxiv.org/abs/2411.12022) |
| `BAO_2D/` | `BAO_2D` | Angular scale of the BAO, with its covariance | [arXiv:2510.16141](https://arxiv.org/abs/2510.16141) |
| `CC/` | `CC` | H(z) from cosmic chronometers, with its covariance | [arXiv:1601.01701](https://arxiv.org/abs/1601.01701), [CCcovariance](https://gitlab.com/mmoresco/CCcovariance) |
| `growth/` | `RSD`, `f` | fσ8(z) and f(z) | [arXiv:2201.07829](https://arxiv.org/abs/2201.07829) |
| `Pantheon_plus/` | `Pantheon+`, `Pantheon+SHOES` | Supernovae and their covariances, with and without the systematic errors | [arXiv:2202.04077](https://arxiv.org/abs/2202.04077), [arXiv:2112.04510](https://arxiv.org/abs/2112.04510) |
| `Union3/` | `Union3` | Binned supernovae, with their covariance | [arXiv:2311.12098](https://arxiv.org/abs/2311.12098) |
| `DES_Dovekie/` | `DES_Dovekie` | Supernovae and their inverse covariance | [arXiv:2511.07517](https://arxiv.org/abs/2511.07517), [DES-SN5YR](https://github.com/des-science/DES-SN5YR) |
| `CMB_acoustic/` | `CMB_PR4`, `CMB_PR4_ACT_SPT` | Mean and covariance of (θ*, ω_b, ω_bc) | [arXiv:2611.33334](https://arxiv.org/abs/2611.33334) |

`BBN` and `CMB θ*` have no files: their values are in `likelihoods/`.

The covariance without systematic errors of Pantheon+ (`Pantheon+SH0ES_STATONLY.cov`) is only used by
`PantheonPlusLikelihood(..., use_sys_cov=False)`, from Python.

## DESI DR1 full shape

`FS_DESI_DR1/` has only the files that SERTAO uses, unchanged, from the value-added catalogue
`full-shape-bao-clustering` v1.0 of DESI DR1. Their SHA-256, in the list distributed with the catalogue
(where `%2B` is `+`):

```
4f836a69b4c1fe9ee9b4edb716e8467ea2c2b7666a0439fa8f3265d63de65c41  likelihood_shapefit_spectrum-poles-rotated%2Bbao-recon_syst-rotation-hod-photo_BGS_BRIGHT-21.5_GCcomb_z0.1-0.4_thetacut0.05.h5
5bdcf7f873b6f9c5168893ea67b10ccdeb7cabb2cc2b106653a79acf85b677a2  likelihood_shapefit_spectrum-poles-rotated%2Bbao-recon_syst-rotation-hod-photo_ELG_LOPnotqso_GCcomb_z1.1-1.6_thetacut0.05.h5
fdad35c791e069c43058298625332c307e53827075126717d8730bda9b30d766  likelihood_shapefit_spectrum-poles-rotated%2Bbao-recon_syst-rotation-hod-photo_LRG_GCcomb_z0.4-0.6_thetacut0.05.h5
b8e08ca9e4de83ef8f667ce6c9e11a5bd72b9ce6fd7562b032937a5abbf4af0f  likelihood_shapefit_spectrum-poles-rotated%2Bbao-recon_syst-rotation-hod-photo_LRG_GCcomb_z0.6-0.8_thetacut0.05.h5
297690bca6a174dd3ec17e851b0e7932126cb903e3b0f635f4ae679538ee0c12  likelihood_shapefit_spectrum-poles-rotated%2Bbao-recon_syst-rotation-hod-photo_LRG_GCcomb_z0.8-1.1_thetacut0.05.h5
bb76db24aa1659eedbccb794ab48a73cef26239eace8147019c737ba18ec67d7  likelihood_shapefit_spectrum-poles-rotated%2Bbao-recon_syst-rotation-hod-photo_QSO_GCcomb_z0.8-2.1_thetacut0.05.h5
```

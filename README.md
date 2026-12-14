# Towards a joint analysis of tSZ cluster counts and the masked power spectrum

**CosmoGold 2026 · Paris.** You scanned the poster. This is the same result, on one page.

The thermal Sunyaev–Zel'dovich sky carries cosmology in the clusters you detect one by one, and again in the unresolved glow from everything fainter. We split that sky at a *Planck*-like signal-to-noise of \(q = 5\). Clusters above the cut go into number counts. The map with those clusters removed is a power spectrum of a different halo population.

**Licong Xu** ([lx256@cam.ac.uk](mailto:lx256@cam.ac.uk)), Íñigo Zubeldia, Boris Bolliet, and Anthony Challinor.
Institute of Astronomy, Kavli Institute for Cosmology, DAMTP, and Cavendish Astrophysics, University of Cambridge.

## Three things to take away

**Without foregrounds, masking is a large cosmological gain.**
Adding the masked power spectrum to cluster counts tightens \(S_8\) by **3.2×**, \(\Omega_{\mathrm{m}}\) by **2.4×**, and \(\sigma_8\) by **1.7×**, relative to counts alone. The unmasked power spectrum leaves the contours almost where the counts already put them.

**With foreground residuals, the cosmology gain goes away.**
Cluster counts still set \(\Omega_{\mathrm{m}}\) and \(\sigma_8\) (the \(S_8\) error moves by about 10%). The masked spectrum instead tightens the residual amplitudes: **4.9×** on the CIB, **2.2×** on infrared sources, and **3.4×** on radio sources.

**Masking can also see baryonic feedback, if the foreground model is good enough.**
On FLAMINGO skies, removing \(q > 5\) clusters shrinks the error bands until feedback differences stand out from the noise. Foreground residuals can still be as large as those error bars, so the gain depends on modelling them accurately.

![Signal-only cosmology tightens when the masked spectrum is added. With foregrounds, the cosmological contours barely move, and the gain moves to the foreground amplitudes.](poster/figs/fig4_mcmc_params_of_interest.png)

*Planck*-like halo-model forecasts. Green is cluster counts alone, red adds the unmasked tSZ spectrum, purple adds the \(q > 5\) masked spectrum. The star is the input cosmology.

## Why the split works

The usual tSZ power spectrum is dominated by a handful of nearby, massive clusters. Those same objects are already in the cluster catalogue, and they generate a huge one-halo trispectrum. Masking them does three things at once:

- the spectrum shifts from a mean mass of about \(7 \times 10^{14}\,M_\odot\) down to about \(3 \times 10^{14}\,M_\odot\), away from the clusters in the counts
- the trispectrum-to-Gaussian error ratio on large scales (\(\ell \lesssim 100\)) drops by about **100×**
- on 1,000 painted skies, the cross-covariance between counts and bandpowers disappears, so the two likelihoods multiply

![The tSZ sky split at q = 5 into an unresolved map and a resolved cluster sample, with the masked power spectrum and the counts in redshift and signal-to-noise.](poster/figs/fig1_schematic.png)

The end-to-end test uses FLAMINGO lightcones with correlated CIB, cluster finding with SZiFi (`sciMMF`), and harmonic ILC \(y\)-maps. CIB deprojection keeps the masked error bars tight (an 8–14% penalty). Extra spectral moments inflate them by factors of several, and the residual foreground power can still match the statistical error.

## Poster and manuscript

- [A0 poster (PDF)](poster/poster.pdf) — the sheet next to the QR code
- [Manuscript, in preparation (PDF)](paper/Xu_et_al_tSZ_joint_analysis_in_prep.pdf)
- Questions and comments: [lx256@cam.ac.uk](mailto:lx256@cam.ac.uk)

## What this repository is

The code builds the multi-frequency FLAMINGO skies behind the poster, finds clusters, and reconstructs Compton-\(y\) maps. The HEALPix maps themselves are large and stay on disk. They are not in git.

### Sky model

Four components, stored separately. Beams, coaddition, and noise are later steps.

- **CMB** — Gaussian realization of the CAMB unlensed TT spectrum (FLAMINGO D3A / DES Y3 cosmology), lensed with the FLAMINGO kappa map.
- **tSZ** — lensed Compton-\(y\) map times the non-relativistic spectral function.
- **kSZ** — lensed Doppler \(b\)-map, frequency independent.
- **CIB** — released bandpass maps at 217/353/545/857 GHz, with 100/143 GHz from a greybody SED at \(z_{\mathrm{eff}} = 1.90\).

### Install

```bash
pip install -e .          # core (tSZ, kSZ, CIB component builders)
pip install -e ".[cmb]"   # + camb, pixell for the lensed CMB step
```

### Build the component maps

```bash
# Planck 6-channel, Nside=4096, components kept separate
flamingo-mock-maps build

# Low-resolution smoke test
flamingo-mock-maps build --nside 256 --frequencies 100 217 857

# Skip CMB lensing
flamingo-mock-maps build --steps tsz ksz cib
```

```python
from flamingo_mock import MockConfig, cmb, tsz, ksz, cib
from flamingo_mock.config import PLANCK_FREQUENCIES_GHZ

cfg = MockConfig(frequencies=PLANCK_FREQUENCIES_GHZ, nside=4096)
cfg.make_dirs()
cmb.make_lensed_cmb(cfg, out_dir=cfg.components_dir / "cmb")
tsz.make_tsz_maps(cfg, out_dir=cfg.components_dir / "tsz")
ksz.make_ksz_map(cfg, out_dir=cfg.components_dir / "ksz")
cib.make_cib_maps(cfg, out_dir=cfg.components_dir / "cib")
```

On this machine the inputs are `/rds/flamingo/L2800N5040/HYDRO_FIDUCIAL/lightcone0_shells` and the outputs are `/rds/rds-lxu/flamingo/integrated_maps_synthetic`. See `data_description.md`.

### Where the rest of the analysis lives

```
src/flamingo_mock/     component maps, power spectra, and the SZiFi cluster-finding wrapper
scripts/run_szifi_*    cluster catalogues and N(q)
scripts/run_hilc.py    harmonic ILC y-maps
scripts/plot_*         figures used in the manuscript and the poster
poster/                CosmoGold 2026 A0 poster
paper/                 manuscript source and PDF
```

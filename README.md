# Towards a Joint Analysis of tSZ Cluster Counts and the Masked Power Spectrum

Galaxy-cluster surveys and diffuse Compton-\(y\) maps both carry cosmological information from the thermal Sunyaev–Zel'dovich (tSZ) effect, but they emphasize different halo populations and sample-variance regimes. Here we treat them as complementary probes in a single pipeline: clusters detected above a fixed signal-to-noise cutoff \(q = 5\) define the number-count sample and are masked from the sky used to measure the tSZ power spectrum. The remaining masked map is sourced mainly by lower-mass, higher-redshift halos than the catalogue, which weakens the one-halo covariance with counts and changes what the joint likelihood constrains relative to counts or an unmasked spectrum alone.

This repository implements that programme on *Planck*-like mock skies: separate multi-frequency components from FLAMINGO lightcones, cluster catalogues from SZiFi (spectrally constrained matched filtering), Compton-\(y\) reconstruction via harmonic internal linear combination, and forecasting code for the joint counts-plus-spectrum analysis. Large HEALPix products live on disk; they are not versioned in git.

Manuscript, in preparation: [PDF](paper/Xu_et_al_tSZ_joint_analysis_in_prep.pdf).

## Results

**Signal only.** Adding the masked power spectrum to cluster counts tightens \(S_8\) by a factor of 3.2, \(\Omega_{\mathrm{m}}\) by 2.4, and \(\sigma_8\) by 1.7, relative to counts alone. Adding the unmasked power spectrum leaves the cosmological contours close to the counts-only result.

**Residual foregrounds.** After marginalising over residual foreground amplitudes, cluster counts dominate the constraints on \(\Omega_{\mathrm{m}}\) and \(\sigma_8\). The joint analysis tightens the foreground amplitudes instead: a factor of 4.9 on the CIB residual, 2.2 on infrared sources, and 3.4 on radio sources. The \(S_8\) uncertainty changes by about 10%.

**Baryonic feedback.** On FLAMINGO lightcones at fixed cosmology, masking \(q > 5\) clusters reduces the sample variance enough for variations in gas fraction and stellar mass to change the shape of the masked spectrum. Exploiting that information requires an accurate model of the foreground residuals, which can remain comparable to the statistical error.

![Constraints from cluster counts, counts plus the unmasked tSZ spectrum, and counts plus the q > 5 masked spectrum.](poster/figs/fig4_mcmc_params_of_interest.png)

*Planck*-like halo-model forecasts. Green is cluster counts alone, red adds the unmasked tSZ spectrum, and purple adds the \(q > 5\) masked spectrum. The star marks the input cosmology.

## Analysis

The total tSZ power spectrum on large scales is dominated by rare, massive, low-redshift clusters. Those halos also enter the cluster catalogue, and they source a large one-halo trispectrum. Masking clusters above \(q = 5\) has three effects:

- the mean halo mass contributing to the spectrum falls from about \(7 \times 10^{14}\,M_\odot\) to about \(3 \times 10^{14}\,M_\odot\)
- the ratio of trispectrum to Gaussian errors at \(\ell \lesssim 100\) drops by about two orders of magnitude
- on 1,000 synthetic skies, the cross-covariance between counts and bandpowers is consistent with zero, so the joint likelihood is the product of the two probes

![The tSZ sky divided at q = 5 into an unresolved map and a resolved cluster sample.](poster/figs/fig1_schematic.png)

The FLAMINGO test builds *Planck*-like multi-frequency skies from hydrodynamical lightcones with correlated cosmic infrared background emission, detects clusters with the spectrally constrained matched filter in SZiFi, and reconstructs Compton-\(y\) maps with harmonic internal linear combination. CIB deprojection preserves the small masked errors, at an 8–14% cost in variance. Deprojecting additional spectral moments increases the errors by factors of several.

A poster summary is available as [PDF](poster/poster.pdf).

## Code

The package builds the multi-frequency mock skies used in the paper: lensed CMB, tSZ, kSZ, and CIB, kept as separate maps. Cluster finding and Compton-\(y\) reconstruction are run from `scripts/`. The HEALPix maps are large and are not stored in git.

### Sky model

- **CMB** — Gaussian realization of the CAMB unlensed TT spectrum (FLAMINGO D3A / DES Y3 cosmology), lensed with the FLAMINGO convergence map.
- **tSZ** — lensed Compton-\(y\) map multiplied by the non-relativistic spectral function.
- **kSZ** — lensed Doppler \(b\)-map. The temperature shift is frequency independent.
- **CIB** — released bandpass maps at 217, 353, 545, and 857 GHz. The 100 and 143 GHz maps are scaled from a greybody SED at \(z_{\mathrm{eff}} = 1.90\).

Beams, coaddition, and instrumental noise are applied in later steps.

### Install

```bash
pip install -e .          # tSZ, kSZ, and CIB maps
pip install -e ".[cmb]"   # plus camb and pixell for the lensed CMB
```

### Component maps

```bash
# Planck frequencies, Nside = 4096, components stored separately
flamingo-mock-maps build

# Low-resolution check
flamingo-mock-maps build --nside 256 --frequencies 100 217 857

# Omit the lensed CMB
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

Inputs and outputs on the local analysis disk are described in `data_description.md`.

### Layout

```
src/flamingo_mock/     component maps, power spectra, and the SZiFi wrapper
scripts/run_szifi_*    cluster catalogues and N(q)
scripts/run_hilc.py    harmonic ILC y-maps
scripts/plot_*         manuscript figures
paper/                 manuscript source and PDF
poster/                summary poster
```

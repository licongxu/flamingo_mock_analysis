# CosmoGold 2026 (Paris) — 2-Minute Flash Talk Script

**Target duration:** 2:00 (120 seconds) · **Word count:** ~275 words (~135 wpm, calm & authoritative conference pace)  
**Slides:** `slides/flash_talk.pdf` (also available as editable `slides/flash_talk.pptx`)  
**Poster:** `poster/poster.pdf` (A0 portrait, `841 × 1189 mm`, sized for `100 × 140 cm` portrait boards)

---

## Slide 1 — Idea, Halo Separation & Cosmology vs. Foregrounds `[0:00 – 1:00]`

**[0:00 – 0:18] Hook & Core Idea *(gesture to top-left schematic)***  
> Good morning/afternoon everyone! The thermal SZ Compton-$y$ sky encodes cosmology both in **individually detected clusters** and in the **unresolved diffuse field**. Usually, the total tSZ power spectrum is dominated by rare, massive low-redshift clusters—giving huge **one-halo trispectrum** sample variance and heavy redundancy with cluster number counts.  
> So we build a **self-consistent joint framework**: we split the sky at signal-to-noise $q_{\mathrm{cat}} = 5$—putting resolved clusters into cluster number counts, and masking them out to measure the **cluster-masked tSZ power spectrum**.

**[0:18 – 0:36] Mechanism *(gesture to middle $\ell=500$ kernel plot & right box)***  
> Modeling intrinsic scatter with exact selection-weighted moments $W_n$, cluster masking cleanly splits the halo mass–redshift populations across $\bar{q}_m = 5$, suppresses the trispectrum-to-Gaussian error ratio by roughly **two orders of magnitude** on large scales, and—as we verify on 1,000 painted mock skies—eliminates the cross-covariance between counts and bandpowers.

**[0:36 – 1:00] Forecast: Opportunity vs. Foregrounds *(gesture left-to-right across the 3 bottom panels)***  
> On *Planck*-like halo-model mocks: in panel (a), **without foregrounds**, adding the masked power spectrum to cluster counts tightens $S_8$ by a factor of **3.2**, while the unmasked spectrum adds almost nothing.  
> However, in panel (b), once we marginalize over residual CIB, infrared, and radio foreground templates, that cosmological gain disappears—because uncorrelated foregrounds survive masking, so **cluster counts anchor cosmology**. Instead, as shown in panel (c), the joint masked analysis collapses the foreground uncertainties—tightening $A_{\mathrm{CIB}}$ by nearly a factor of **5**.

---

## Slide 2 — Probing Baryonic Feedback in FLAMINGO & Poster Invite `[1:00 – 2:00]`

**[1:00 – 1:18] Pivot & End-to-End Pipeline *(gesture to header & left 2-panel figure)***  
> That naturally raises a second question: **if cluster counts anchor cosmology, can the reduced variance of the masked power spectrum constrain baryonic feedback?**  
> To test this end-to-end, we build six-band *Planck* HFI mock skies from the **FLAMINGO** hydrodynamical simulations with spatially correlated CIB, detect clusters with **SZiFi** spectrally constrained matched filters (`sciMMF`), and reconstruct $y$-maps with **pyILC** harmonic ILC.

**[1:18 – 1:42] Feedback Signatures *(gesture to left blue curves vs. wide grey unmasked band)***  
> On the left, the wide grey band is the unmasked trispectrum uncertainty—it completely hides feedback differences below $\ell \sim 300$. After $q>5$ masking, the blue error band collapses: stronger AGN feedback ($f_{\mathrm{gas}} - 8\sigma$) cuts cluster counts by **14%** and produces a strong scale-dependent tilt—suppressing high-$\ell$ power while boosting low-$\ell$ power—while lowering the stellar-mass calibration ($M_\star - 1\sigma$) boosts counts by **5%** and gives a flat **4%** excess, both exceeding $1\sigma$ across multipoles.

**[1:42 – 2:00] Systematics Caveat & Poster Invitation *(gesture to right HILC plot & bottom bar)***  
> Finally, on the right, our end-to-end test highlights the key limitation: `sciMMF` stabilizes cluster counts against correlated CIB, and fiducial CIB-deprojected HILC preserves these tight statistical errors with only an 8 to 14 percent penalty—yet the remaining foreground biases can still match or exceed the statistical error, making **accurate foreground modeling** essential.  
> Please come visit my poster for the full halo-model equations, trispectrum covariance tests, and CIB-deprojection results. Thank you!

---

## Quick Timing Checkpoints
- **0:35** — Finishing top row of Slide 1, moving to the 3 MCMC panels.
- **1:00** — Click to **Slide 2** right on the minute mark.
- **1:42** — Move to the right-hand HILC caveat panel.
- **1:55** — Deliver the poster invitation and smile!

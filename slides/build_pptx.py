#!/usr/bin/env python3
"""Build editable PowerPoint (.pptx) decks matching the exact cosmic-obsidian
visual identity of our LaTeX PDF poster (poster/poster.pptx, A0 portrait) and
2-slide flash talk (slides/flash_talk.pptx, 16:9 widescreen).
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
POSTER_DIR = ROOT / "poster"
SLIDES_DIR = ROOT / "slides"

# Matching Cosmic-Obsidian Palette
C_DARK = RGBColor(0x07, 0x10, 0x21)
C_MID = RGBColor(0x10, 0x23, 0x42)
C_CYAN = RGBColor(0x38, 0xBD, 0xF8)
C_TEAL = RGBColor(0x0D, 0x7C, 0x8C)
C_GOLD = RGBColor(0xE6, 0xA8, 0x32)
C_BLUE = RGBColor(0x00, 0x55, 0xA4)
C_PURPLE = RGBColor(0x7B, 0x32, 0x94)
C_AMBER = RGBColor(0xC4, 0x55, 0x00)
C_BG = RGBColor(0xE8, 0xEE, 0xF5)
C_TINT = RGBColor(0xF2, 0xF6, 0xFB)
C_WARM = RGBColor(0xFD, 0xF5, 0xEE)
C_PTINT = RGBColor(0xF7, 0xEF, 0xFB)
C_BORDER = RGBColor(0xC6, 0xD3, 0xE1)
C_INK = RGBColor(0x11, 0x1A, 0x26)
C_MUTED = RGBColor(0x4A, 0x5B, 0x6E)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_LIGHT_TEXT = RGBColor(0xCF, 0xE8, 0xFA)


def add_rect(slide, x, y, w, h, fill_rgb, border_rgb=None, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.04
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_rgb
    if border_rgb is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = border_rgb
        shp.line.width = Pt(1.0)
    return shp


def add_pic_fit(slide, path: Path, x, y, max_w, max_h, center_x=True, center_y=True):
    im = Image.open(path)
    iw, ih = im.size
    aspect = iw / ih
    if max_w / max_h > aspect:
        h = max_h
        w = h * aspect
    else:
        w = max_w
        h = w / aspect
    px = x + (max_w - w) / 2.0 if center_x else x
    py = y + (max_h - h) / 2.0 if center_y else y
    return slide.shapes.add_picture(str(path), Inches(px), Inches(py), width=Inches(w), height=Inches(h))


def add_textbox(slide, x, y, w, h, paragraphs, font_name="Georgia", valign=MSO_ANCHOR.TOP):
    """paragraphs: list of dicts with keys: runs=[(text, size_pt, bold, italic, rgb)], align, space_after"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, pspec in enumerate(paragraphs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = pspec.get("align", PP_ALIGN.LEFT)
        p.space_after = Pt(pspec.get("space_after", 3))
        for text, size_pt, bold, italic, rgb in pspec["runs"]:
            r = p.add_run()
            r.text = text
            r.font.name = pspec.get("font", font_name)
            r.font.size = Pt(size_pt)
            r.font.bold = bold
            r.font.italic = italic
            r.font.color.rgb = rgb
    return tb


def build_slides_pptx() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    add_rect(s1, 0, 0, 13.333, 1.22, C_DARK)
    add_rect(s1, 0, 1.22, 4.5, 0.06, C_GOLD)
    add_rect(s1, 4.5, 1.22, 8.833, 0.06, C_CYAN)

    add_textbox(
        s1, 0.42, 0.16, 8.75, 0.98,
        [
            {"font": "Arial", "space_after": 4, "runs": [
                ("Joint tSZ Cluster Counts & Masked Power Spectrum", 24, True, False, C_WHITE),
            ]},
            {"font": "Arial", "space_after": 0, "runs": [
                ("Licong Xu ", 13.5, True, False, C_WHITE),
                ("(IoA & KICC, Cambridge)  •  Í. Zubeldia, B. Bolliet, A. Challinor  |  ", 13.0, False, False, C_LIGHT_TEXT),
                ("CosmoGold 2026, Paris", 13.0, True, False, C_GOLD),
            ]},
        ],
    )

    # White logo badge (Cambridge, IoA, KICC)
    add_rect(s1, 9.25, 0.15, 3.75, 0.92, C_WHITE, C_CYAN, rounded=True)
    add_pic_fit(s1, SLIDES_DIR / "logos/cam_crest.png", 9.35, 0.23, 1.85, 0.76)
    add_rect(s1, 11.27, 0.26, 0.015, 0.70, C_BORDER)
    add_pic_fit(s1, SLIDES_DIR / "logos/ioa.png", 11.35, 0.20, 0.76, 0.82)
    add_rect(s1, 12.16, 0.26, 0.015, 0.70, C_BORDER)
    add_pic_fit(s1, SLIDES_DIR / "logos/kicc.png", 12.22, 0.20, 0.74, 0.82)

    # Top row visuals
    add_pic_fit(s1, SLIDES_DIR / "figs/slide1_schematic.png", 0.35, 1.40, 6.35, 2.30)
    add_pic_fit(s1, SLIDES_DIR / "figs/slide1_kernels.png", 6.78, 1.38, 3.25, 2.34)

    # Right summary box
    add_rect(s1, 10.15, 1.40, 2.85, 2.32, C_TINT, rounded=True)
    add_rect(s1, 10.15, 1.40, 0.10, 2.32, C_BLUE)
    add_textbox(
        s1, 10.35, 1.50, 2.58, 2.15,
        [
            {"font": "Arial", "space_after": 6, "runs": [("Masking q_cat = 5:", 15, True, False, C_DARK)]},
            {"font": "Georgia", "space_after": 5, "runs": [
                ("▸ ", 13, True, False, C_BLUE),
                ("Exact Wₙ moments (C₁ₕ ∝ W₂, T ∝ W₄)", 13, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 5, "runs": [
                ("▸ ", 13, True, False, C_BLUE),
                ("Cuts 1-halo trispectrum (~100× lower σᵀ/σᴳ)", 13, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("▸ ", 13, True, False, C_BLUE),
                ("Eliminates CNC–Dℓ cross-cov. (10³ mocks)", 13, False, False, C_INK),
            ]},
        ],
    )

    add_rect(s1, 0.38, 3.82, 12.60, 0.015, C_BORDER)

    # Bottom hero 3-panel MCMC (Parameters of interest only)
    add_pic_fit(s1, SLIDES_DIR / "figs/slide1_contours_3panel.png", 0.35, 3.90, 12.63, 3.18)

    add_textbox(
        s1, 0.40, 7.12, 11.5, 0.30,
        [{"font": "Georgia", "space_after": 0, "runs": [
            ("Planck-like halo-model Cobaya MCMC (q_cat = 5, 18 Planck bins): parameters of interest only (prior-driven parameters omitted).", 11.5, False, True, C_MUTED),
        ]}],
    )
    add_textbox(
        s1, 12.1, 7.12, 0.9, 0.30,
        [{"font": "Arial", "align": PP_ALIGN.RIGHT, "space_after": 0, "runs": [("1 / 2", 12.5, True, False, C_DARK)]}],
    )

    # =========================================================================
    # SLIDE 2
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_rect(s2, 0, 0, 13.333, 1.22, C_DARK)
    add_rect(s2, 0, 1.22, 4.5, 0.06, C_GOLD)
    add_rect(s2, 4.5, 1.22, 8.833, 0.06, C_CYAN)

    add_textbox(
        s2, 0.42, 0.16, 12.5, 0.98,
        [
            {"font": "Arial", "space_after": 4, "runs": [
                ("At Fixed Cosmology: Probing Baryonic Feedback in FLAMINGO Mocks", 24, True, False, C_WHITE),
            ]},
            {"font": "Arial", "space_after": 0, "runs": [
                ("End-to-end 6-band Planck HFI skies (FLAMINGO L1_m9, corr. CIB, D3A)  →  ", 13.5, False, False, C_LIGHT_TEXT),
                ("SZiFi sciMMF (q_opt > 5) + pyILC HILC (r₁ × r₂)", 13.5, True, False, C_WHITE),
            ]},
        ],
    )

    # Left hero feedback plot + summary box
    add_pic_fit(s2, SLIDES_DIR / "figs/slide2_feedback_truth.png", 0.35, 1.40, 8.35, 3.45)

    add_rect(s2, 0.38, 4.95, 8.32, 1.25, C_TINT, rounded=True)
    add_rect(s2, 0.38, 4.95, 0.10, 1.25, C_BLUE)
    add_textbox(
        s2, 0.58, 5.02, 8.00, 1.12,
        [
            {"font": "Georgia", "space_after": 6, "runs": [
                ("▸ ", 13.5, True, False, C_BLUE),
                ("f_gas − 8σ (stronger AGN): ", 13.5, True, False, C_INK),
                ("−14% CNC, high-ℓ suppression & low-ℓ boost (>1σ masked).", 13.5, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("▸ ", 13.5, True, False, C_BLUE),
                ("M_* − 1σ (−0.14 dex SMF): ", 13.5, True, False, C_INK),
                ("+5% CNC & flat +4% ICM boost (>1σ across ℓ masked).", 13.5, False, False, C_INK),
            ]},
        ],
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Right HILC caveat plot + box
    add_pic_fit(s2, SLIDES_DIR / "figs/slide2_hilc_caveat.png", 8.90, 1.40, 4.10, 2.84)

    add_rect(s2, 8.90, 4.35, 4.10, 1.85, C_WARM, rounded=True)
    add_rect(s2, 8.90, 4.35, 0.10, 1.85, C_AMBER)
    add_textbox(
        s2, 9.10, 4.44, 3.82, 1.70,
        [
            {"font": "Arial", "space_after": 5, "runs": [("End-to-End Systematics:", 14.0, True, False, C_DARK)]},
            {"font": "Georgia", "space_after": 5, "runs": [
                ("• ", 12.8, True, False, C_AMBER),
                ("sciMMF cuts CIB-rand. bias (+20% → +4%).", 12.8, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("• ", 12.8, True, False, C_AMBER),
                ("CIB-deproj. HILC keeps tiny errors (+8–14%) & stable residuals, yet ", 12.8, False, False, C_INK),
                ("FG bias ≳ σ_stat ⇒ accurate FG modeling is essential.", 12.8, True, False, C_INK),
            ]},
        ],
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Bottom dark banner
    add_rect(s2, 0, 6.40, 13.333, 1.10, C_DARK)
    add_rect(s2, 0, 6.40, 4.5, 0.06, C_GOLD)
    add_rect(s2, 4.5, 6.40, 8.833, 0.06, C_CYAN)

    add_textbox(
        s2, 0.42, 6.52, 8.85, 0.90,
        [
            {"font": "Georgia", "space_after": 4, "runs": [
                ("Take-home: ", 13.5, True, False, C_GOLD),
                ("Cluster masking collapses trispectrum variance, opening a new window on foregrounds & baryonic feedback—contingent on accurate FG modeling.", 13.5, False, False, C_WHITE),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("Visit my poster ", 13.2, True, False, C_LIGHT_TEXT),
                ("for halo-model equations, covariance tests, CIB deprojection, & FLAMINGO details!", 13.2, False, False, C_WHITE),
            ]},
        ],
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_textbox(
        s2, 9.45, 6.52, 3.55, 0.90,
        [
            {"font": "Courier New", "align": PP_ALIGN.RIGHT, "space_after": 2, "runs": [("github.com/licongxu/flamingo_mock_analysis", 10.5, False, False, C_LIGHT_TEXT)]},
            {"font": "Courier New", "align": PP_ALIGN.RIGHT, "space_after": 3, "runs": [("lx256@cam.ac.uk", 11.5, False, False, C_LIGHT_TEXT)]},
            {"font": "Arial", "align": PP_ALIGN.RIGHT, "space_after": 0, "runs": [("2 / 2", 12.5, True, False, C_WHITE)]},
        ],
        valign=MSO_ANCHOR.MIDDLE,
    )

    out = SLIDES_DIR / "flash_talk.pptx"
    prs.save(str(out))
    print(f"Wrote {out}")


def build_poster_pptx() -> None:
    """Build an editable A0 Portrait (33.11 x 46.81 in) PowerPoint version of the poster."""
    prs = Presentation()
    prs.slide_width = Inches(33.11)
    prs.slide_height = Inches(46.81)
    blank = prs.slide_layouts[6]
    sl = prs.slides.add_slide(blank)

    # Background
    add_rect(sl, 0, 0, 33.11, 46.81, C_BG)

    # Header (y = 0 .. 4.84 in)
    add_rect(sl, 0, 0, 33.11, 4.72, C_DARK)
    add_rect(sl, 0, 4.72, 11.0, 0.13, C_GOLD)
    add_rect(sl, 11.0, 4.72, 22.11, 0.13, C_CYAN)

    add_textbox(
        sl, 0.85, 0.42, 22.3, 4.05,
        [
            {"font": "Arial", "space_after": 10, "runs": [
                ("COSMOGOLD 2026  |  PARIS  |  THERMAL SUNYAEV–ZEL'DOVICH COSMOLOGY", 21, True, False, C_GOLD),
            ]},
            {"font": "Arial", "space_after": 8, "runs": [
                ("Towards a Joint Analysis of tSZ Cluster Counts\nand the Masked Power Spectrum", 52, True, False, C_WHITE),
            ]},
            {"font": "Georgia", "space_after": 12, "runs": [
                ("Opportunities and Limitations for Cosmology, Residual Foregrounds, and Baryonic Feedback", 26, False, True, C_LIGHT_TEXT),
            ]},
            {"font": "Arial", "space_after": 4, "runs": [
                ("Licong Xu¹² (lx256@cam.ac.uk),  Íñigo Zubeldia¹²³,  Boris Bolliet²⁴,  Anthony Challinor¹²³", 23, True, False, C_WHITE),
            ]},
            {"font": "Arial", "space_after": 0, "runs": [
                ("¹Institute of Astronomy  •  ²Kavli Institute for Cosmology (KICC)  •  ³DAMTP  •  ⁴Cavendish Astrophysics, University of Cambridge", 18, False, False, C_BORDER),
            ]},
        ],
    )

    # Official Logos Card (1: Cambridge, 2: IoA, 3: KICC)
    add_rect(sl, 23.70, 0.44, 8.62, 3.86, C_WHITE, C_CYAN, rounded=True)
    add_pic_fit(sl, POSTER_DIR / "logos/cam_crest.png", 24.3, 0.65, 7.4, 1.15)
    add_rect(sl, 24.2, 1.97, 7.6, 0.03, C_BORDER)
    add_pic_fit(sl, POSTER_DIR / "logos/ioa.png", 24.35, 2.15, 3.5, 1.95)
    add_rect(sl, 28.00, 2.18, 0.03, 1.90, C_BORDER)
    add_pic_fit(sl, POSTER_DIR / "logos/kicc.png", 28.20, 2.15, 3.5, 1.95)

    # Executive Summary Ribbon (y = 5.04 .. 6.38 in)
    kpi_specs = [
        (0.63, C_BLUE, "01  •  JOINT FORMALISM", "Mask q > 5 Clusters",
         "• Split sky into CNC + masked C_ℓ^{yy}\n• ~100× lower trispectrum; zero cross-cov"),
        (8.66, C_PURPLE, "02  •  SIGNAL-ONLY MCMC", "3.2× Tighter S₈",
         "• 2.4× Ωₘ, 1.7× σ₈ vs. CNC alone\n• Unmasked C_ℓ^{yy} adds negligible gain"),
        (16.69, C_AMBER, "03  •  WITH FOREGROUNDS", "4.9× Tighter A_CIB",
         "• CNC anchors cosmology (Δσ_S8 ~ 10%)\n• Masked C_ℓ^{yy} pins A_IR (2.2×), A_RS (3.4×)"),
        (24.72, C_TEAL, "04  •  FLAMINGO FEEDBACK", "Unlocks AGN & M_*",
         "• Masking reveals >1σ feedback shifts\n• sciMMF cuts CIB bias; HILC needs FG model"),
    ]
    for kx, kcol, ktag, khead, kbody in kpi_specs:
        add_rect(sl, kx, 5.04, 7.76, 1.34, C_WHITE, C_BORDER, rounded=True)
        add_rect(sl, kx, 5.04, 7.76, 0.10, kcol)
        add_textbox(
            sl, kx + 0.18, 5.18, 7.40, 1.15,
            [
                {"font": "Arial", "space_after": 2, "runs": [(ktag, 14, True, False, kcol)]},
                {"font": "Arial", "space_after": 3, "runs": [(khead, 23, True, False, C_DARK)]},
                {"font": "Georgia", "space_after": 0, "runs": [(kbody, 15.5, False, False, C_INK)]},
            ],
        )

    def panel(x, y, w, h, num, title):
        add_rect(sl, x, y, w, h, C_WHITE, C_BORDER, rounded=True)
        add_rect(sl, x, y, w, 0.67, C_DARK)
        add_rect(sl, x, y + 0.64, 2.2, 0.05, C_GOLD)
        add_rect(sl, x + 2.2, y + 0.64, w - 2.2, 0.05, C_CYAN)
        add_textbox(
            sl, x + 0.30, y + 0.10, w - 0.60, 0.52,
            [{"font": "Arial", "space_after": 0, "runs": [
                (f"{num}  ", 26, True, False, C_GOLD),
                (title, 26, True, False, C_WHITE),
            ]}],
            valign=MSO_ANCHOR.MIDDLE,
        )

    # Section I (y = 6.65 .. 15.12 in)
    panel(0.63, 6.65, 31.85, 8.46, "I.", "Joint Halo-Model Formalism: Cluster Counts & Masked tSZ Power Spectrum")
    add_textbox(
        sl, 0.98, 7.48, 15.2, 7.4,
        [
            {"font": "Georgia", "space_after": 8, "runs": [
                ("▸ Motivation: ", 19.5, True, False, C_BLUE),
                ("Compton-y probes both detected clusters (CNC) and diffuse unresolved gas (C_ℓ^{yy}).", 19.5, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 10, "runs": [
                ("▸ Self-consistent sky split (q_cat = 5): ", 19.5, True, False, C_BLUE),
                ("Unified halo model (Tinker+08 HMF, Arnaud+10 GNFW, 1 − b = 0.709, σ_lnY = 0.173).", 19.5, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 8, "runs": [
                ("• Selection-weighted moments Wₙ(M,z) couple scatter to non-detection: C_ℓ^{1h,mask} ∝ ∫ |ȳ_ℓ|² W₂,  C_ℓ^{2h,mask} ∝ P_lin [∫ b_h ȳ_ℓ W₁]²,  T_{ℓℓ'}^{mask} ∝ ∫ |ȳ_ℓ|² |ȳ_{ℓ'}|² W₄.", 19, False, False, C_DARK),
            ]},
            {"font": "Georgia", "space_after": 8, "runs": [
                ("• Bandpower covariance: M_{bb'}^{mask} = δ_{bb'} · 2(C_b^{mask})² / [(2ℓ_b+1) f_sky Δℓ_b] + T̄_{bb'}^{mask} / (4π f_sky).", 19, False, False, C_DARK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("▸ Unmasked limit (q_cat → ∞): ", 18.5, True, False, C_MID),
                ("Wₙ → exp(n² σ_lnY² / 2); unresolved fraction W₀ = 1 − χ̂.", 18.5, False, False, C_INK),
            ]},
        ],
    )
    add_pic_fit(sl, POSTER_DIR / "figs/fig1_schematic.png", 16.4, 7.42, 15.6, 6.25)
    add_textbox(
        sl, 16.4, 13.75, 15.6, 1.20,
        [
            {"font": "Georgia", "space_after": 4, "runs": [
                ("▸ Detected (q ≥ 5): ", 17.5, True, False, C_BLUE),
                ("10×5 binned CNC likelihood N(z,q); masked within max(4θ₅₀₀, 2θ_FWHM).", 17.5, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("▸ Unresolved (q < 5): ", 17.5, True, False, C_BLUE),
                ("Masked power spectrum D_ℓ^{yy,mask} via NaMaster MASTER pseudo-C_ℓ.", 17.5, False, False, C_INK),
            ]},
        ],
    )

    # Section II (y = 15.39 .. 23.93 in)
    panel(0.63, 15.39, 31.85, 8.54, "II.", "Halo Mass–Redshift Kernels, Non-Gaussian Covariance Suppression & Probe Decoupling")
    add_pic_fit(sl, POSTER_DIR / "figs/fig2_kernels_and_variance.png", 0.95, 16.20, 16.3, 5.50)
    add_pic_fit(sl, POSTER_DIR / "figs/fig3_corrmat.png", 17.55, 16.20, 14.5, 5.50)
    add_textbox(
        sl, 0.98, 21.78, 16.2, 2.00,
        [
            {"font": "Georgia", "space_after": 4, "runs": [
                ("▸ Redundant unmasked sky (Fig. 2a): ", 18, True, False, C_BLUE),
                ("Unmasked C_ℓ^{yy} (7.0×10¹⁴ M_⊙, z≈0.22) strongly overlaps CNC (6.1×10¹⁴ M_⊙, z≈0.23).", 18, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 4, "runs": [
                ("▸ Disjoint mass–z reach: ", 18, True, False, C_BLUE),
                ("Masking q>5 shifts below q̄ₘ=5 (3.1×10¹⁴ M_⊙, z≈0.35) ⇒ independent lower-mass/higher-z halos.", 18, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("▸ Trispectrum collapse (Fig. 2b): ", 18, True, False, C_BLUE),
                ("Cuts σᵀ/σᴳ by ~100× at ℓ ≲ 100 (Gaussian-like).", 18, False, False, C_INK),
            ]},
        ],
    )
    add_textbox(
        sl, 17.58, 21.78, 14.4, 2.00,
        [
            {"font": "Georgia", "space_after": 4, "runs": [
                ("▸ Empirical test: ", 18, True, False, C_MID),
                ("10³ full-sky JXPaint + cosmocnc realizations (q_obs ≥ 5 + NaMaster).", 18, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 4, "runs": [
                ("▸ Unmasked sky (Fig. 3a): ", 18, True, False, C_MID),
                ("Strong off-diag. trispectrum coupling + r ≈ 0.25 cross-corr. with low-z CNC.", 18, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("▸ Masked sky (Fig. 3b): ", 18, True, False, C_MID),
                ("Diagonalizes D_ℓ & erases CNC–D_ℓ cross-block ⇒ ln L_joint = ln L_CNC + ln L_PS.", 18, False, False, C_INK),
            ]},
        ],
    )

    # Section III (y = 24.21 .. 33.15 in)
    panel(0.63, 24.21, 31.85, 8.94, "III.", "Halo-Model MCMC Inference: Cosmology vs. Residual Foregrounds (Parameters of Interest)")
    add_pic_fit(sl, POSTER_DIR / "figs/fig4_mcmc_params_of_interest.png", 0.95, 25.02, 20.1, 6.60)
    add_textbox(
        sl, 0.98, 31.70, 20.0, 1.30,
        [
            {"font": "Georgia", "space_after": 4, "runs": [
                ("▸ MCMC setup: ", 17.5, True, False, C_PURPLE),
                ("Cobaya + hmfast/cosmopower on Planck-like mocks; truth (Ωₘ,σ₈,S₈)=(0.310,0.780,0.792), A_X=1; prior-driven params omitted.", 17.5, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("▸ Joint likelihood: ", 17.5, True, False, C_PURPLE),
                ("10×5 Poisson CNC + 18-bin Hartlap-corrected D_ℓ; FG templates D = D^{tSZ} + Σ A_X D^X (Planck 2015 CIB/IR/RS).", 17.5, False, False, C_INK),
            ]},
        ],
    )
    add_rect(sl, 21.35, 25.10, 10.75, 3.60, C_PTINT, rounded=True)
    add_rect(sl, 21.35, 25.10, 0.14, 3.60, C_PURPLE)
    add_textbox(
        sl, 21.65, 25.25, 10.25, 3.30,
        [
            {"font": "Arial", "space_after": 6, "runs": [("Signal-Only Regime (Fig. 4a)", 21, True, False, C_PURPLE)]},
            {"font": "Georgia", "space_after": 6, "runs": [
                ("▸ Disjoint halos + Gaussianized cov: ", 19.5, True, False, C_DARK),
                ("Tightens (Ωₘ, σ₈, S₈) by 2.4×, 1.7×, 3.2× vs. CNC alone (S₈ = 0.799 ± 0.009).", 19.5, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("▸ Unmasked PS: ", 19.5, True, False, C_DARK),
                ("Negligible gain (σ_S8 stays 0.029).", 19.5, False, False, C_INK),
            ]},
        ],
    )
    add_rect(sl, 21.35, 28.95, 10.75, 3.95, C_WARM, rounded=True)
    add_rect(sl, 21.35, 28.95, 0.14, 3.95, C_AMBER)
    add_textbox(
        sl, 21.65, 29.10, 10.25, 3.65,
        [
            {"font": "Arial", "space_after": 6, "runs": [("Residual FG Marginalization (Fig. 4b–c)", 21, True, False, C_AMBER)]},
            {"font": "Georgia", "space_after": 6, "runs": [
                ("▸ Cosmology: ", 19.5, True, False, C_DARK),
                ("Uncorrelated FGs survive masking (higher FG/tSZ) ⇒ CNC anchors cosmology (Δσ_S8 ~ 10%).", 19.5, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("▸ Foregrounds: ", 19.5, True, False, C_DARK),
                ("Masked C_ℓ^{yy} tightens A_CIB (4.9×, ±0.020), A_IR (2.2×, ±0.033), A_RS (3.4×, ±0.107) vs. unmasked.", 19.5, False, False, C_INK),
            ]},
        ],
    )

    # Section IV (y = 33.43 .. 44.80 in)
    panel(0.63, 33.43, 31.85, 11.37, "IV.", "End-to-End FLAMINGO Hydrodynamical Mocks: Baryonic Feedback, Correlated CIB & HILC")
    # Top Goal & Pipeline strip
    add_rect(sl, 0.96, 34.24, 31.18, 0.62, C_DARK, rounded=True)
    add_rect(sl, 0.96, 34.24, 0.14, 0.62, C_TEAL)
    add_textbox(
        sl, 1.25, 34.30, 30.7, 0.50,
        [{"font": "Arial", "space_after": 0, "runs": [
            ("Goal & Pipeline:  ", 17.5, True, False, C_GOLD),
            ("With CNC anchoring cosmology under FGs, test baryonic feedback & correlated CIB at fixed D3A cosmology on full-sky FLAMINGO L1_m9 (6 Planck HFI bands) via SZiFi sciMMF (q_opt > 5) + pyILC HILC (r₁ × r₂).", 17.0, False, False, C_WHITE),
        ]}],
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_pic_fit(sl, SLIDES_DIR / "figs/slide2_feedback_truth.png", 0.96, 34.98, 15.35, 6.75)
    add_rect(sl, 0.96, 41.85, 15.35, 2.72, C_TINT, rounded=True)
    add_rect(sl, 0.96, 41.85, 0.14, 2.72, C_BLUE)
    add_textbox(
        sl, 1.22, 41.95, 14.95, 2.52,
        [
            {"font": "Arial", "space_after": 4, "runs": [("Noiseless Compton-y: Pure Baryonic-Feedback Sensitivity", 18.5, True, False, C_BLUE)]},
            {"font": "Georgia", "space_after": 4, "runs": [
                ("▸ Why mask? ", 18, True, False, C_DARK),
                ("Unmasked trispectrum (grey) hides feedback; q>5 masking (blue) exposes >1σ shifts.", 18, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 4, "runs": [
                ("▸ f_gas − 8σ (stronger AGN): ", 18, True, False, C_DARK),
                ("Cuts high-ℓ power & lifts low-ℓ via extended pressure + fewer masked clusters.", 18, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("▸ M_* − 1σ (−0.14 dex SMF): ", 18, True, False, C_DARK),
                ("More hot ICM gas ⇒ flat +4% boost (>1σ across ℓ after masking).", 18, False, False, C_INK),
            ]},
        ],
    )
    add_pic_fit(sl, POSTER_DIR / "figs/fig5_flamingo_cnc.png", 16.75, 34.98, 15.38, 3.35)
    add_textbox(
        sl, 16.75, 38.38, 15.38, 1.25,
        [
            {"font": "Georgia", "space_after": 3, "runs": [
                ("▸ Correlated-CIB test (top left): ", 17.2, True, False, C_TEAL),
                ("sciMMF cuts CIB-randomization count shift from +20% (iMMF) → +4%.", 17.2, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("▸ Blind feedback counts (top right): ", 17.2, True, False, C_TEAL),
                ("sciMMF recovers −14% (f_gas−8σ: 2453) & +5% (M_*−1σ: 2996) vs. fiducial (2857).", 17.2, False, False, C_INK),
            ]},
        ],
    )
    add_pic_fit(sl, POSTER_DIR / "figs/fig8_hilc_summary_wide.png", 16.75, 39.70, 15.38, 3.55)
    add_textbox(
        sl, 16.75, 43.30, 15.38, 1.35,
        [
            {"font": "Georgia", "space_after": 3, "runs": [
                ("▸ Cluster-correlated CIB (bottom left): ", 17.2, True, False, C_AMBER),
                ("Without deproj., masking drops |D_ℓ^{res,CIB}| to 59% (ℓ≈90); fiducial CIB deproj. stabilizes CIB.", 17.2, False, False, C_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("▸ HILC FG caveat (bottom right): ", 17.2, True, False, C_AMBER),
                ("Fiducial CIB deproj. adds only +8–14% error (vs. 5–6× for moments), yet FG bias ≳ σ_stat ⇒ FG modeling essential.", 17.2, False, False, C_INK),
            ]},
        ],
    )

    # Footer (y = 45.04 .. 46.81 in)
    add_rect(sl, 0, 45.04, 33.11, 1.77, C_DARK)
    add_rect(sl, 0, 45.04, 11.0, 0.11, C_GOLD)
    add_rect(sl, 11.0, 45.04, 22.11, 0.11, C_CYAN)
    add_textbox(
        sl, 0.85, 45.22, 23.2, 1.48,
        [
            {"font": "Arial", "space_after": 4, "runs": [("TAKEAWAYS", 19, True, False, C_GOLD)]},
            {"font": "Georgia", "space_after": 3, "runs": [
                ("(1) ", 18.5, True, False, C_CYAN),
                ("Masking q > 5 clusters collapses the 1h trispectrum & decouples C_ℓ^{yy,mask} from CNC (3.2× tighter S₈ without FGs).", 18.5, False, False, C_WHITE),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("(2) ", 18.5, True, False, C_CYAN),
                ("Under free FGs, CNC anchors cosmology while masked C_ℓ^{yy} pins residual FGs (4.9× tighter A_CIB); at fixed cosmology, masking unlocks baryonic feedback (accurate FG modeling essential).", 18.5, False, False, C_WHITE),
            ]},
        ],
    )
    add_textbox(
        sl, 24.3, 45.22, 8.0, 1.48,
        [
            {"font": "Courier New", "align": PP_ALIGN.RIGHT, "space_after": 4, "runs": [("github.com/licongxu/flamingo_mock_analysis", 16.5, False, False, C_LIGHT_TEXT)]},
            {"font": "Courier New", "align": PP_ALIGN.RIGHT, "space_after": 4, "runs": [("github.com/licongxu/JXPaint  |  lx256@cam.ac.uk", 16.5, False, False, C_LIGHT_TEXT)]},
            {"font": "Arial", "align": PP_ALIGN.RIGHT, "space_after": 0, "runs": [("CSC–Cambridge & STFC funded", 15, False, False, C_BORDER)]},
        ],
    )

    out = POSTER_DIR / "poster.pptx"
    prs.save(str(out))
    print(f"Wrote {out}")


if __name__ == "__main__":
    build_slides_pptx()
    build_poster_pptx()

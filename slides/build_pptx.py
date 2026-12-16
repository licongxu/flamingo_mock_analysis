#!/usr/bin/env python3
"""Build editable PowerPoint (.pptx) decks matching the exact cosmic-obsidian
visual identity of our LaTeX PDF poster (poster/poster.pptx, A0 portrait) and
2-slide flash talk (slides/flash_talk.pptx, 16:9 widescreen).
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from PIL import Image, ImageEnhance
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
        for run in pspec["runs"]:
            text, size_pt, bold, italic, rgb = run[:5]
            script = run[5] if len(run) > 5 else None
            r = p.add_run()
            r.text = text
            r.font.name = pspec.get("font", font_name)
            r.font.size = Pt(size_pt)
            r.font.bold = bold
            r.font.italic = italic
            r.font.color.rgb = rgb
            if script == "sub":
                r._r.get_or_add_rPr().set("baseline", "-25000")
            elif script == "sup":
                r._r.get_or_add_rPr().set("baseline", "30000")
    return tb


# Hybrid Academic / Cosmic-Obsidian Slide Palette (matched to poster)
C_SLIDE_NAVY = RGBColor(0x12, 0x28, 0x4B)
C_SLIDE_ACCENT = RGBColor(0x1D, 0x4E, 0x89)
C_SLIDE_PURPLE = RGBColor(0x7B, 0x32, 0x94)
C_SLIDE_RUST = RGBColor(0x8C, 0x2D, 0x19)
C_SLIDE_INK = RGBColor(0x1C, 0x21, 0x27)
C_SLIDE_MUTED = RGBColor(0x55, 0x60, 0x6E)
C_SLIDE_RULE = RGBColor(0xCF, 0xD6, 0xDF)
C_SLIDE_SKY_SUB = RGBColor(0xC9, 0xD5, 0xE3)
C_SLIDE_SKY_GOLD = RGBColor(0xE5, 0xBE, 0x67)


def _crop_banner_stream(bg_path: Path, y0_frac: float, y1_frac: float, darken: float = 0.58) -> BytesIO:
    """Crop a horizontal strip of cluster_bg.png and apply a subtle dark scrim."""
    im = Image.open(bg_path).convert("RGB")
    w, h = im.size
    cropped = im.crop((0, int(round(y0_frac * h)), w, int(round(y1_frac * h))))
    darkened = ImageEnhance.Brightness(cropped).enhance(darken)
    bio = BytesIO()
    darkened.save(bio, format="PNG")
    bio.seek(0)
    return bio


def _add_slide_card(slide, x, y, w, h, accent_rgb=C_SLIDE_ACCENT):
    # Subtle drop shadow
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x + 0.035), Inches(y + 0.035), Inches(w), Inches(h))
    sh.adjustments[0] = 0.02
    sh.fill.solid()
    sh.fill.fore_color.rgb = RGBColor(0xD4, 0xDC, 0xE6)
    sh.line.fill.background()

    # Crisp white card
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = 0.02
    shp.fill.solid()
    shp.fill.fore_color.rgb = C_WHITE
    shp.line.color.rgb = C_BORDER
    shp.line.width = Pt(0.6)

    # Top colored accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + 0.04), Inches(y), Inches(w - 0.08), Inches(0.055))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent_rgb
    bar.line.fill.background()
    return shp


def build_slides_pptx() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    bg_path = SLIDES_DIR / "figs/cluster_bg.png"

    header_h = 1.167  # 14.0 mm / 90 mm * 7.5 in
    rule_h = 0.050

    # =========================================================================
    # SLIDE 1 — Hybrid academic canvas + cosmic cluster header/footer banners
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    add_rect(s1, 0, 0, 13.333, 7.5, C_BG)

    # Header banner (slightly taller on Slide 1 to hold subtitle cleanly)
    h1_h = 1.250
    s1.shapes.add_picture(
        _crop_banner_stream(bg_path, 0.0, h1_h / 7.5, darken=0.58),
        Inches(0), Inches(0), width=Inches(13.333), height=Inches(h1_h),
    )
    add_rect(s1, 0, h1_h, 4.0, rule_h, C_SLIDE_SKY_GOLD)
    add_rect(s1, 4.0, h1_h, 9.333, rule_h, C_CYAN)

    add_textbox(
        s1, 0.42, 0.09, 8.70, 1.08,
        [
            {"font": "Arial", "space_after": 1, "runs": [
                ("Joint tSZ Cluster Counts & Masked Power Spectrum", 21.5, True, False, C_WHITE),
            ]},
            {"font": "Georgia", "space_after": 2, "runs": [
                ("Opportunities and Limitations for Cosmology and Baryonic Feedback", 12.0, False, True, C_LIGHT_TEXT),
            ]},
            {"font": "Arial", "space_after": 0, "runs": [
                ("Licong Xu ", 11.2, True, False, C_WHITE),
                ("(Cambridge) • Íñigo Zubeldia, Boris Bolliet, Anthony Challinor  |  ", 11.0, False, False, C_SLIDE_SKY_SUB),
                ("CosmoGold 2026, Paris", 11.0, False, True, C_SLIDE_SKY_GOLD),
            ]},
        ],
    )

    # Clean minimal white institutional logo badge
    logo_card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.29), Inches(0.17), Inches(3.67), Inches(0.91))
    logo_card.adjustments[0] = 0.08
    logo_card.fill.solid()
    logo_card.fill.fore_color.rgb = C_WHITE
    logo_card.line.color.rgb = C_CYAN
    logo_card.line.width = Pt(0.75)
    add_pic_fit(s1, SLIDES_DIR / "logos/cam_crest.png", 9.39, 0.25, 1.84, 0.74)
    add_rect(s1, 11.30, 0.29, 0.012, 0.66, C_SLIDE_RULE)
    add_pic_fit(s1, SLIDES_DIR / "logos/ioa.png", 11.38, 0.26, 0.68, 0.72)
    add_rect(s1, 12.12, 0.29, 0.012, 0.66, C_SLIDE_RULE)
    add_pic_fit(s1, SLIDES_DIR / "logos/kicc.png", 12.19, 0.26, 0.68, 0.72)

    # Top row: Motivation + Kernels (left) | Idea + Schematic (right)
    _add_slide_card(s1, 0.375, 1.41, 7.25, 2.46, accent_rgb=C_SLIDE_NAVY)
    add_textbox(
        s1, 0.50, 1.45, 3.80, 2.30,
        [
            {"font": "Arial", "space_after": 5, "runs": [
                ("Motivation", 14.8, True, False, C_SLIDE_NAVY),
            ]},
            {"font": "Georgia", "space_after": 5, "runs": [
                ("1. ", 11.8, True, False, C_SLIDE_ACCENT),
                ("Massive local clusters:\n", 11.8, True, False, C_SLIDE_INK),
                ("Y", 11.8, False, True, C_SLIDE_INK),
                (" ∝ ", 11.8, False, False, C_SLIDE_INK),
                ("M", 11.8, False, True, C_SLIDE_INK),
                ("5/3", 11.8, False, False, C_SLIDE_INK, "sup"),
                (" ", 11.8, False, False, C_SLIDE_INK),
                ("E", 11.8, False, True, C_SLIDE_INK),
                ("(", 11.8, False, False, C_SLIDE_INK),
                ("z", 11.8, False, True, C_SLIDE_INK),
                (")", 11.8, False, False, C_SLIDE_INK),
                ("2/3", 11.8, False, False, C_SLIDE_INK, "sup"),
                (" ", 11.8, False, False, C_SLIDE_INK),
                ("D", 11.8, False, True, C_SLIDE_INK),
                ("A", 11.8, False, True, C_SLIDE_INK, "sub"),
                ("−2", 11.8, False, False, C_SLIDE_INK, "sup"),
                ("(", 11.8, False, False, C_SLIDE_INK),
                ("z", 11.8, False, True, C_SLIDE_INK),
                (").", 11.8, False, False, C_SLIDE_INK),
            ]},
            {"font": "Georgia", "space_after": 5, "runs": [
                ("2. ", 11.8, True, False, C_SLIDE_ACCENT),
                ("Huge variance (trispectrum):\n", 11.8, True, False, C_SLIDE_INK),
                ("Total tSZ power spectrum is dominated by just a few clusters.", 11.8, False, False, C_SLIDE_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("3. ", 11.8, True, False, C_SLIDE_ACCENT),
                ("Redundant halo range:\n", 11.8, True, False, C_SLIDE_INK),
                ("Total power spectrum and CNC probe a similar halo range  →", 11.8, False, False, C_SLIDE_INK),
            ]},
        ],
    )
    add_pic_fit(s1, SLIDES_DIR / "figs/slide1_kernels.png", 4.46, 1.44, 3.07, 2.27)

    _add_slide_card(s1, 7.76, 1.34, 5.20, 2.49, accent_rgb=C_SLIDE_ACCENT)
    add_textbox(
        s1, 7.88, 1.43, 4.96, 0.25,
        [{"font": "Arial", "space_after": 0, "runs": [
            ("Idea  ", 14.2, True, False, C_SLIDE_NAVY),
            ("—  Split resolved clusters from unresolved sky", 11.4, False, False, C_SLIDE_MUTED),
        ]}],
    )
    add_pic_fit(s1, SLIDES_DIR / "figs/slide1_schematic.png", 7.86, 1.66, 4.98, 1.86)
    add_textbox(
        s1, 8.95, 3.53, 1.85, 0.24,
        [{"font": "Arial", "align": PP_ALIGN.CENTER, "space_after": 0, "runs": [
            ("Masked tSZ power spectrum", 9.4, True, False, C_SLIDE_ACCENT),
        ]}],
    )
    add_textbox(
        s1, 11.00, 3.53, 1.75, 0.24,
        [{"font": "Arial", "align": PP_ALIGN.CENTER, "space_after": 0, "runs": [
            ("Cluster Number Counts", 9.4, True, False, C_SLIDE_NAVY),
        ]}],
    )

    # Bottom row: 3-panel MCMC flanked directly by (a) and (b)-(c) explanations
    _add_slide_card(s1, 0.375, 3.95, 12.583, 3.03, accent_rgb=C_SLIDE_PURPLE)
    add_textbox(
        s1, 0.50, 4.18, 2.35, 2.55,
        [
            {"font": "Arial", "space_after": 6, "runs": [
                ("(a) No Foregrounds", 13.5, True, False, C_SLIDE_PURPLE),
            ]},
            {"font": "Georgia", "space_after": 6, "runs": [
                ("– ", 11.8, True, False, C_SLIDE_PURPLE),
                ("Masking strongly tightens (Ωₘ, σ₈).", 11.8, False, False, C_SLIDE_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("– ", 11.8, True, False, C_SLIDE_PURPLE),
                ("Unmasked power spectrum adds little.", 11.8, False, False, C_SLIDE_INK),
            ]},
        ],
    )
    add_rect(s1, 2.94, 4.10, 0.012, 2.74, C_SLIDE_RULE)
    add_pic_fit(s1, SLIDES_DIR / "figs/slide1_contours_3panel.png", 3.00, 4.08, 7.33, 2.70)
    add_rect(s1, 10.39, 4.10, 0.012, 2.74, C_SLIDE_RULE)
    add_textbox(
        s1, 10.50, 4.10, 2.38, 2.70,
        [
            {"font": "Arial", "space_after": 5, "runs": [
                ("(b–c) With FG", 13.5, True, False, C_SLIDE_PURPLE),
            ]},
            {"font": "Georgia", "space_after": 6, "runs": [
                ("D_ℓ = D_ℓ^{tSZ} + A_{CIB} D_ℓ^{CIB}\n    + A_{IR} D_ℓ^{IR} + A_{RS} D_ℓ^{RS}", 10.0, False, True, C_SLIDE_NAVY),
            ]},
            {"font": "Georgia", "space_after": 6, "runs": [
                ("(b) ", 11.2, True, False, C_SLIDE_PURPLE),
                ("Cosmology is constrained by CNC.", 11.2, False, False, C_SLIDE_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("(c) ", 11.2, True, False, C_SLIDE_PURPLE),
                ("CNC + masked PS tightens foreground amplitudes, not cosmological parameters.", 11.2, False, False, C_SLIDE_INK),
            ]},
        ],
    )

    # Dark cosmos footer strip
    f1_y = 7.10
    add_rect(s1, 0, f1_y - 0.035, 4.0, 0.035, C_SLIDE_SKY_GOLD)
    add_rect(s1, 4.0, f1_y - 0.035, 9.333, 0.035, C_CYAN)
    s1.shapes.add_picture(
        _crop_banner_stream(bg_path, f1_y / 7.5, 1.0, darken=0.42),
        Inches(0), Inches(f1_y), width=Inches(13.333), height=Inches(7.5 - f1_y),
    )
    add_textbox(
        s1, 0.42, 7.14, 4.00, 0.28,
        [{"font": "Courier New", "align": PP_ALIGN.LEFT, "space_after": 0, "runs": [
            ("lx256@cam.ac.uk", 11.5, False, False, C_SLIDE_SKY_SUB),
        ]}],
    )
    add_textbox(
        s1, 12.05, 7.14, 0.87, 0.28,
        [{"font": "Arial", "align": PP_ALIGN.RIGHT, "space_after": 0, "runs": [
            ("1 / 2", 13.0, True, False, C_WHITE),
        ]}],
    )

    # =========================================================================
    # SLIDE 2 — Hybrid academic canvas + cosmic cluster header/footer banners
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_rect(s2, 0, 0, 13.333, 7.5, C_BG)

    # Header banner
    s2.shapes.add_picture(
        _crop_banner_stream(bg_path, 0.0, header_h / 7.5, darken=0.58),
        Inches(0), Inches(0), width=Inches(13.333), height=Inches(header_h),
    )
    add_rect(s2, 0, header_h, 4.0, rule_h, C_SLIDE_SKY_GOLD)
    add_rect(s2, 4.0, header_h, 9.333, rule_h, C_CYAN)

    add_textbox(
        s2, 0.42, 0.16, 10.35, 0.48,
        [{"font": "Arial", "space_after": 0, "runs": [
            ("Compare with FLAMINGO Mocks & Baryonic Feedback?", 23.0, True, False, C_WHITE),
        ]}],
    )
    add_textbox(
        s2, 10.88, 0.23, 2.04, 0.36,
        [{"font": "Arial", "align": PP_ALIGN.RIGHT, "space_after": 0, "runs": [
            ("CosmoGold 2026, Paris", 13.0, False, True, C_SLIDE_SKY_GOLD),
        ]}],
    )
    add_textbox(
        s2, 0.42, 0.66, 12.50, 0.36,
        [{"font": "Arial", "space_after": 0, "runs": [
            ("6-band ", 13.0, False, False, C_SLIDE_SKY_SUB),
            ("Planck", 13.0, False, True, C_SLIDE_SKY_SUB),
            (" HFI mocks (FLAMINGO hydro + correlated CIB)  →  ", 13.0, False, False, C_SLIDE_SKY_SUB),
            ("CIB-deprojected matched filter + ILC ", 13.0, True, False, C_WHITE),
            ("y", 13.0, True, True, C_WHITE),
            ("-map", 13.0, True, False, C_WHITE),
        ]}],
    )

    # Left white card: FLAMINGO vs Planck Data (Fig. 11 simplified)
    _add_slide_card(s2, 0.375, 1.34, 3.375, 5.01, accent_rgb=C_SLIDE_ACCENT)
    add_pic_fit(s2, SLIDES_DIR / "figs/slide2_planck_vs_flamingo.png", 0.48, 1.44, 3.18, 2.71)
    add_rect(s2, 0.54, 4.25, 3.04, 0.012, C_SLIDE_RULE)
    add_textbox(
        s2, 0.54, 4.37, 3.04, 1.85,
        [
            {"font": "Georgia", "space_after": 7, "runs": [
                ("– ", 11.8, True, False, C_SLIDE_ACCENT),
                ("Total sky: ", 11.8, True, False, C_SLIDE_INK),
                ("FLAMINGO sits above Planck (higher amplitude).", 11.8, False, False, C_SLIDE_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("– ", 11.8, True, False, C_SLIDE_ACCENT),
                ("Masked (q > 6): ", 11.8, True, False, C_SLIDE_INK),
                ("Drops below Planck (but depends on foreground cleaning).", 11.8, False, False, C_SLIDE_INK),
            ]},
        ],
    )

    # Middle white card: Lower masked variance -> Baryonic feedback sensitivity
    _add_slide_card(s2, 3.88, 1.34, 5.53, 5.01, accent_rgb=C_SLIDE_NAVY)
    add_rect(s2, 4.02, 1.46, 5.26, 0.57, C_TINT, rounded=True)
    add_rect(s2, 4.02, 1.46, 0.065, 0.57, C_SLIDE_ACCENT)
    add_textbox(
        s2, 4.15, 1.49, 5.06, 0.52,
        [{"font": "Arial", "space_after": 0, "runs": [
            ("Lower masked variance  ⇒  ", 12.2, True, False, C_SLIDE_NAVY),
            ("possible to distinguish baryonic feedback at large scales with the masked tSZ power spectrum.", 12.2, False, False, C_SLIDE_NAVY),
        ]}],
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_pic_fit(s2, SLIDES_DIR / "figs/slide2_feedback_truth.png", 3.98, 2.13, 5.33, 2.23)
    add_rect(s2, 4.05, 4.45, 5.20, 0.012, C_SLIDE_RULE)
    add_rect(s2, 6.67, 4.58, 0.012, 1.62, C_SLIDE_RULE)
    add_textbox(
        s2, 4.02, 4.55, 2.57, 1.70,
        [{"font": "Georgia", "space_after": 0, "runs": [
            ("– ", 11.4, True, False, C_SLIDE_ACCENT),
            ("Stronger AGN (f_gas − 8σ): ", 11.4, True, False, C_SLIDE_INK),
            ("expels gas to larger radii (cuts small scales, boosts large scales) and leaves more clusters unresolved.", 11.4, False, False, C_SLIDE_INK),
        ]}],
    )
    add_textbox(
        s2, 6.78, 4.55, 2.52, 1.70,
        [{"font": "Georgia", "space_after": 0, "runs": [
            ("– ", 11.4, True, False, C_SLIDE_ACCENT),
            ("Lower stellar mass (M⋆ − 1σ): ", 11.4, True, False, C_SLIDE_INK),
            ("more hot ICM gas boosts tSZ power and counts across scales.", 11.4, False, False, C_SLIDE_INK),
        ]}],
    )

    # Right white card: HILC caveat plot + brief systematics takeaways (no numbers)
    _add_slide_card(s2, 9.55, 1.34, 3.41, 5.01, accent_rgb=C_SLIDE_RUST)
    add_pic_fit(s2, SLIDES_DIR / "figs/slide2_hilc_caveat.png", 9.65, 1.44, 3.21, 2.25)
    add_rect(s2, 9.72, 3.79, 3.07, 0.012, C_SLIDE_RULE)
    add_textbox(
        s2, 9.72, 3.90, 3.07, 2.30,
        [
            {"font": "Arial", "space_after": 6, "runs": [
                ("Foreground Caveat", 13.8, True, False, C_SLIDE_RUST),
            ]},
            {"font": "Georgia", "space_after": 7, "runs": [
                ("– ", 12.2, True, False, C_SLIDE_RUST),
                ("Foreground residuals exceed the statistical error bars.", 12.2, False, False, C_SLIDE_INK),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("– ", 12.2, True, False, C_SLIDE_RUST),
                ("Extracting this feedback information depends on accurate foreground modelling.", 12.2, True, False, C_SLIDE_INK),
            ]},
        ],
    )

    # Bottom take-home & poster invitation in dark cosmos footer banner
    f2_y = 6.467
    add_rect(s2, 0, f2_y - 0.042, 4.0, 0.042, C_SLIDE_SKY_GOLD)
    add_rect(s2, 4.0, f2_y - 0.042, 9.333, 0.042, C_CYAN)
    s2.shapes.add_picture(
        _crop_banner_stream(bg_path, f2_y / 7.5, 1.0, darken=0.38),
        Inches(0), Inches(f2_y), width=Inches(13.333), height=Inches(7.5 - f2_y),
    )

    add_textbox(
        s2, 0.42, 6.56, 8.50, 0.88,
        [
            {"font": "Georgia", "space_after": 4, "runs": [
                ("Take-home: ", 13.0, True, False, C_SLIDE_SKY_GOLD),
                ("Masking resolved clusters cuts large-scale variance, unlocking foregrounds & baryonic feedback—given accurate FG modelling.", 13.0, False, False, C_WHITE),
            ]},
            {"font": "Georgia", "space_after": 0, "runs": [
                ("Visit my poster for full details!", 12.0, False, True, C_SLIDE_SKY_SUB),
            ]},
        ],
    )
    add_textbox(
        s2, 9.10, 6.54, 2.80, 0.90,
        [
            {"font": "Courier New", "align": PP_ALIGN.RIGHT, "space_after": 3, "runs": [
                ("lx256@cam.ac.uk", 11.2, False, False, C_SLIDE_SKY_SUB),
            ]},
            {"font": "Arial", "align": PP_ALIGN.RIGHT, "space_after": 4, "runs": [
                ("Code/Paper QR →", 10.8, False, False, C_SLIDE_SKY_GOLD),
            ]},
            {"font": "Arial", "align": PP_ALIGN.RIGHT, "space_after": 0, "runs": [
                ("2 / 2", 13.0, True, False, C_WHITE),
            ]},
        ],
    )
    qr_card = s2.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(12.05), Inches(6.58), Inches(0.88), Inches(0.85))
    qr_card.adjustments[0] = 0.08
    qr_card.fill.solid()
    qr_card.fill.fore_color.rgb = C_WHITE
    qr_card.line.color.rgb = C_CYAN
    qr_card.line.width = Pt(0.6)
    add_pic_fit(s2, SLIDES_DIR / "logos/github_qr.png", 12.11, 6.62, 0.76, 0.77)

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

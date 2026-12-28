---
name: Bowhead Paper Studio
description: Calibrated stationery workbench for conditional VAE handwriting synthesis on preset paper substrates
colors:
  primary: "#2563EB"
  primary-deep: "#1D4ED8"
  primary-tint: "#EFF6FF"
  stage-ground: "#F1F5F9"
  ledger-ground: "#FFFFFF"
  subtle-surface: "#F8FAFC"
  ink-primary: "#0F172A"
  ink-secondary: "#334155"
  ink-muted: "#475569"
  border-hairline: "#E2E8F0"
  border-strong: "#CBD5E1"
  danger-ink: "#B91C1C"
  danger-bg: "#FEF2F2"
  ballpoint-blue: "#1B3B6F"
  fountain-black: "#181A1F"
  graphite-pencil: "#4B525E"
  crimson-ink: "#991B1B"
typography:
  headline:
    fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
    fontSize: "1.5rem"
    fontWeight: 700
    lineHeight: 1.2
    letterSpacing: "-0.025em"
  title:
    fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
    fontSize: "0.8125rem"
    fontWeight: 600
    lineHeight: 1.3
    letterSpacing: "-0.01em"
  body:
    fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
    fontSize: "0.8125rem"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace"
    fontSize: "0.71875rem"
    fontWeight: 600
    lineHeight: 1.2
rounded:
  sm: "4px"
  md: "6px"
spacing:
  xs: "6px"
  sm: "10px"
  md: "18px"
  lg: "24px"
components:
  button-primary:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.ledger-ground}"
    rounded: "{rounded.md}"
    padding: "13px 16px"
  button-primary-hover:
    backgroundColor: "{colors.primary-deep}"
  stock-pill:
    backgroundColor: "{colors.subtle-surface}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.md}"
    padding: "8px 10px"
  stock-pill-active:
    backgroundColor: "{colors.primary}"
    textColor: "{colors.ledger-ground}"
    rounded: "{rounded.md}"
    padding: "8px 10px"
---

# Design System: Bowhead Paper Studio

## Overview

**Creative North Star: "The Calibrated Survey Workbench"**

Bowhead Paper Studio merges the structural discipline of a cartographic survey folio—a left calibration ledger paired with a baseline-indexed specimen sheet—with the daylight clarity of a modern studio workbench. The visual system separates deterministic stationery geometry from generative CVAE handwriting: the control rail uses crisp tabular-numeral matrices and unmodulated cobalt state pills, while the drafting stage frames the ruled paper sheet as a physical artifact flanked by a numbered baseline gutter (`01`–`16`).

Refuses decorative card nesting, gradient headings, and AI-hallucinated paper textures in favor of exact geometric rulings (`7.1mm` College Ruled, `5.0mm` Quad Graph, Dot Matrix, Yellow Legal Pad, and Archival Blank).

**Key Characteristics:**
- Fixed-scale `420px / 1fr` ledger-and-stage split divided by a `2px solid #2563EB` datum line.
- Numbered baseline index gutter (`01`–`16`) registered pixel-for-pixel to the paper sheet's horizontal rulings.
- 2x2 tabular calibration matrix (`TEMP: 0.45`, `CONSISTENCY: 0.85`, `WRITER SEED`, `KERNING`) using `tabular-nums`.
- Four real ink pigment formulations composited via alpha transparency directly over the preset paper rulings.

## Colors

A daylight-first high-contrast slate and pure white workbench anchored by a single cobalt datum accent (`#2563EB`) and four authentic pen-ink pigments.

### Primary
- **Cobalt Datum** (`#2563EB`): Active stationery stock pills, active ink formulation chips, the `2px` vertical datum rule dividing the control ledger from the drafting stage, range slider tracks, and primary action buttons.
- **Deep Cobalt** (`#1D4ED8`): Hover and active state for the primary inscription button.
- **Cobalt Wash** (`#EFF6FF`): Subtle hover highlight on unselected stationery stock pills.

### Secondary
- **Ballpoint Blue Ink** (`#1B3B6F`): Default handwritten pen pigment composited onto the paper sheet.
- **Fountain Black Ink** (`#181A1F`): High-density carbon ink pigment option.
- **Graphite 2B** (`#4B525E`): Semi-translucent mechanical pencil graphite pigment option.
- **Archival Crimson Ink** (`#991B1B`): Editorial and grading red ink pigment option.

### Neutral
- **Ledger White** (`#FFFFFF`): Background of the left control rail and the college-ruled / graph paper substrates.
- **Drafting Stage Slate** (`#F1F5F9`): Recessed cool-slate canvas surrounding the paper sheet on the right stage.
- **Subtle Control Surface** (`#F8FAFC`): Input fields, unselected pills, and the numbered baseline index gutter.
- **Deep Slate Ink** (`#0F172A`): Primary headings, button labels, and active numeric readouts.
- **Secondary Slate** (`#334155`): Section metadata, parameter labels, and baseline gutter indices.
- **Hairline Divider** (`#E2E8F0`) & **Control Border** (`#CBD5E1`): `1px` structural divisions inside the ledger rail.

### Named Rules
**The Datum Boundary Rule.** The `2px solid #2563EB` vertical rule appears only twice across the entire screen: between the left control ledger and the stage, and between the baseline index gutter and the paper sheet.

## Typography

**Display & UI Font:** System UI Sans (`-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif`)
**Technical & Passage Font:** System Monospace (`ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace`)

**Character:** Clean, unpretentious workhorse UI typography paired with tabular monospace telemetry so numeric sliders and baseline coordinates never jitter during live scrubbing.

### Hierarchy
- **Headline** (`700`, `1.5rem` / `24px`, `1.2` line-height, `-0.025em` tracking): Application title in the top ledger plate.
- **Title** (`600`, `0.8125rem` / `13px`, `1.3` line-height, `-0.01em` tracking): Control section headings (`Stationery Stock Preset`, `Manuscript Passage`, `Ink Formulation`).
- **Body** (`400`, `0.8125rem` / `13px`, `1.5` line-height): Monospace manuscript passage textarea.
- **Label** (`600`, `0.71875rem` / `11.5px`, `1.2` line-height, `tabular-nums`): Datum bar telemetry, pitch readouts, and 2x2 calibration matrix headers.

### Named Rules
**The Tabular Telemetry Rule.** Every numeric readout, seed badge, line counter, and gutter index must declare `font-variant-numeric: tabular-nums`.

## Layout

Desktop uses a full-height two-column grid (`grid-template-columns: 420px 1fr`). The left `420px` ledger rail houses all stationery, passage, ink, and latent calibration controls separated by `18px` vertical rhythm and `1px solid #E2E8F0` horizontal rules. The right `1fr` stage centers the `638px`-wide survey frame (`38px` baseline index gutter + `600px × 780px` logical display of the `1360 × 1760` 2x Retina paper sheet) beneath a compact telemetry and export bar. Below `1160px` viewport width, the layout collapses to a single column with the control ledger stacked above the paper stage.

## Elevation & Depth

Surfaces inside the control ledger are strictly flat (`box-shadow: none`), relying on `1px` borders (`#CBD5E1` / `#E2E8F0`) and tonal contrast between `#FFFFFF` and `#F8FAFC`. Depth is reserved exclusively for the physical stationery sheet on the drafting stage.

### Shadow Vocabulary
- **Stationery Sheet Elevation** (`box-shadow: 0 20px 44px rgba(15, 23, 42, 0.12)`): Applied solely to `.survey-frame` to lift the paper sheet off the `#F1F5F9` stage ground without a competing outer border.

### Named Rules
**The Single-Elevation Rule.** Never combine a `1px` border with a drop shadow on the same container; the control rail uses borders, and the paper frame uses a soft offset shadow.

## Shapes

Controls use crisp, compact `6px` border radii (`4px` on compact seed inputs and `3px` on the outer paper frame) to echo the rectangular precision of cut stationery stock and survey fieldbooks.

## Components

### Buttons
- **Shape:** Compact `6px` radius (`border-radius: 6px`).
- **Primary (`Inscribe onto Paper Sheet`):** Full-width `#2563EB` background, `#FFFFFF` `14px` semibold label with inline `16px` stroke SVG pen-nib icon, `13px 16px` padding.
- **Hover / Focus:** Transitions to `#1D4ED8` in `140ms`; keyboard focus shows a `2px solid #2563EB` outline at `2px` offset.

### Chips & Stationery Stock Pills
- **Style:** 2-column grid of `6px`-radius buttons (`#F8FAFC` background, `1px solid #CBD5E1` border, `12.5px` semibold `#0F172A` text).
- **State:** Active stock pill and active ink chip switch to solid `#2563EB` fill with `#FFFFFF` text; hover on inactive pills tints the background to `#EFF6FF` with `#2563EB` border.

### Inputs & Passage Field
- **Style:** `#F8FAFC` background, `1px solid #CBD5E1` stroke, `6px` radius, `10px 12px` padding, monospace `13px` text.
- **Focus:** `2px solid #2563EB` focus ring with `caret-color: #2563EB`.

### Signature Component: Baseline-Indexed Survey Frame
- **Structure:** A horizontal flex container joining the `38px` `.index-gutter` (`#F8FAFC` background, `1px solid #2563EB` right datum rule, `63.8px` top header offset, sixteen `40.77px`-tall numbered rows `01`–`16`) directly to the `600px × 780px` paper viewport so every index number aligns with its corresponding horizontal paper rule.

## Do's and Don'ts

### Do:
- **Do** keep paper templates (`college_ruled`, `graph_paper`, `dot_grid`, `legal_pad`, `archival_blank`) 100% deterministic and geometric so rulings never shift across renders.
- **Do** default the CVAE sampling temperature to `0.45` and writer hand consistency to `0.85` for legible, single-writer cohesion.
- **Do** align every line of synthesized glyphs and baseline gutter numbers (`01`–`16`) to the exact `92px` Retina line pitch (`40.77px` logical CSS pitch).

### Don't:
- **Don't** place kickers, eyebrows, or `01 / 02 / 03` section numbers above control headings in the sidebar.
- **Don't** clip words mid-token at the right paper margin; always measure rendered word pixel widths and wrap whole words to the next ruled baseline.
- **Don't** add drop shadows to sidebar cards or combine borders with wide soft shadows on the same element.

---
version: 1
slug: "paper-app-py"
primary_target: "paper_app.py"
related_targets: []
---

# Surface Brief: paper_app.py

## Scope & Mode
- **Surface:** `paper_app.py` (Dedicated Paper Studio web application on `http://127.0.0.1:7861`)
- **Mode:** `operate`

## Audience & Task
- **Audience:** Students, researchers, and ML practitioners composing multi-line handwritten passages on deterministic preset stationery sheets.
- **Task:** Select a preset paper substrate (College Ruled, 5mm Quad Graph, Dot Matrix Grid, Yellow Legal Pad, or Blank Archival Sheet), enter multi-line text, configure ink formulation, sampling temperature (`0.45` default), writer hand consistency (`0.85` default), or draw a reference glyph to anchor the writer style, inspect the baseline-indexed paper sheet live, and export a high-resolution PNG.

## Direction contract

THESIS: Combines the calibrated layout topology of the Cartographic Survey Folio—a structured left control ledger with tabular 2x2 parameter readouts and a numbered baseline-index gutter flanking the preset paper sheet—with the crisp, daylight palette of the Standard Modern App Workbench (`#FFFFFF` ledger rail, `#0F172A` slate typography, `#2563EB` cobalt primary accent, `#F1F5F9` stage ground). Refuses generic floating cards and random AI-generated paper backgrounds in favor of exact geometric stationery presets.

OWN-WORLD: Pure white control ledger (`#FFFFFF`) divided by `1px solid #E2E8F0` hairlines and a `2px solid #2563EB` datum rule separating the control rail from the cool slate drafting stage (`#F1F5F9`). Active paper stock and ink formulation pills use flat `#2563EB` cobalt fills with white text; tabular parameter readouts (`TEMP: 0.45`, `CONSISTENCY: 0.85`, `SEED: #0042`, `PITCH: 7.1mm`) sit in a 2x2 monospace grid; the paper sheet is flanked on the left by a `#F8FAFC` numbered baseline index gutter (`01`..`18`) aligned pixel-for-pixel to the paper's horizontal rules.

STORY: The visitor immediately sees a physical-scale stationery sheet on the right stage already inscribed with real 47-class EMNIST CVAE handwriting aligned to numbered baselines, understands that paper stock and writer hand consistency are independently controllable, and inscribes or downloads their own passage in one click.

FIRST VIEWPORT: A two-column `420px / 1fr` desktop grid (`100vh` split workspace). Left column: header plate with live `EMNIST-47 CVAE` and `TEMP: 0.45` datum bar, 2x2 + 1 preset paper stock selector pills, multi-line passage editor with character/line telemetry, 4 ink formulation chips (Ballpoint Blue, Fountain Black, Graphite 2B, Crimson Ink), 2x2 tabular parameter dials, collapsible single-glyph style-anchor sketchpad, and primary `#0F172A` / `#2563EB` action bar. Right column: `#F1F5F9` stage centering the fixed-scale paper frame (`38px` numbered baseline index gutter + `680px` preset paper sheet) with top export toolbar.

FORM: Candidate 6 (Cartographic Survey Folio topology translated into the user-pinned Standard Modern App Workbench daylight palette `#FFFFFF` / `#0F172A` / `#2563EB` / `#F1F5F9`), `seed:ae5e68f182cc405c`.

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance.

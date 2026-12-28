"""Dedicated Paper Studio web application for writing multi-line CVAE-synthesized
handwritten passages onto deterministic preset stationery sheets.

Combines the Cartographic Survey Folio layout (calibrated left control ledger, 2x2 tabular
parameter matrix, and numbered baseline-index gutter flanking the paper sheet) with the
Standard Modern App Workbench daylight palette (#FFFFFF, #0F172A, #2563EB, #F1F5F9).

Launch command:
    python paper_app.py
"""

from __future__ import annotations

import argparse
import base64
import io
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from config import ClassifierConfig, CVAEConfig, PathConfig
from data.preprocessing import preprocess_digit_image
from inference.anchors import Anchor
from inference.generator import DigitGenerator
from inference.paper_renderer import (
    INK_FORMULATIONS,
    PAPER_PRESETS,
    render_handwritten_paper,
)
from inference.recognizer import DigitRecognizer
from utils.charmap import char_to_index


class Drawing(BaseModel):
    image: str
    slot: int | None = Field(default=None, ge=1, le=3)
    character: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9]$")


class PaperRenderRequest(BaseModel):
    """Request payload for rendering multi-line handwritten text onto preset paper."""

    text: str = Field(
        default=(
            "Field Observation Note 2026\n\n"
            "Every character on this ruled sheet is synthesized locally by our 62 class "
            "Conditional VAE at default temperature 0.45.\n\n"
            "Because the paper substrate is an exact geometric preset, switching writer "
            "seeds or ink colors keeps the rulings stationary while preserving a single "
            "coherent writer hand."
        )
    )
    paper_type: str = Field(default="college_ruled")
    ink_color: str = Field(default="ballpoint_blue")
    temperature: float = Field(default=0.45, ge=0.10, le=1.80)
    style_consistency: float = Field(default=0.85, ge=0.00, le=1.00)
    letter_spacing: int = Field(default=6, ge=-4, le=24)
    font_size_px: int = Field(default=52, ge=38, le=72)
    seed: int | None = Field(default=42)
    style_image_data_url: str | None = Field(default=None)
    drawings: list[Drawing] = Field(default_factory=list, max_length=3)


class PaperStudioService:
    """Lazy-loading model service for the Paper Studio FastAPI application."""

    def __init__(
        self,
        classifier_checkpoint: Path | None = None,
        cvae_checkpoint: Path | None = None,
        device: str = "auto",
    ) -> None:
        self.classifier_path = classifier_checkpoint or ClassifierConfig().checkpoint_path
        self.cvae_path = cvae_checkpoint or CVAEConfig().checkpoint_path
        self.device = device
        self._generator: DigitGenerator | None = None
        self._recognizer: DigitRecognizer | None = None
        self.last_png_bytes: bytes | None = None

    def get_generator(self) -> DigitGenerator:
        if not self.cvae_path.is_file():
            raise HTTPException(
                status_code=503,
                detail=(
                    f"CVAE checkpoint not found at '{self.cvae_path}'. "
                    "Run: python -m training.train_generator"
                ),
            )
        if self._generator is None:
            self._generator = DigitGenerator(
                checkpoint_path=self.cvae_path,
                device=self.device,
            )
        return self._generator

    def get_recognizer(self) -> DigitRecognizer:
        if not self.classifier_path.is_file():
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Classifier checkpoint not found at '{self.classifier_path}'. "
                    "Run: python -m training.train_classifier"
                ),
            )
        if self._recognizer is None:
            self._recognizer = DigitRecognizer(
                checkpoint_path=self.classifier_path,
                device=self.device,
            )
        return self._recognizer


def _decode_data_url_to_pil(data_url: str) -> Image.Image:
    """Decode a base64 PNG data URL from an HTML5 canvas into a PIL Image."""
    if "," in data_url:
        _, encoded = data_url.split(",", 1)
    else:
        encoded = data_url
    raw_bytes = base64.b64decode(encoded)
    return Image.open(io.BytesIO(raw_bytes)).copy()


PAPER_STUDIO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Bowhead Paper Studio — Preset Stationery &amp; CVAE Handwriting</title>
<style>
  :root {
    --bg-stage: #F1F5F9;
    --bg-ledger: #FFFFFF;
    --bg-subtle: #F8FAFC;
    --ink-primary: #0F172A;
    --ink-secondary: #334155;
    --ink-muted: #475569;
    --accent-cobalt: #2563EB;
    --accent-cobalt-hover: #1D4ED8;
    --accent-cobalt-tint: #EFF6FF;
    --border-hairline: #E2E8F0;
    --border-strong: #CBD5E1;
    --danger-ink: #B91C1C;
    --danger-bg: #FEF2F2;
  }

  * {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
  }

  ::selection {
    background-color: #DBEAFE;
    color: #1E3A8A;
  }

  html, body {
    height: 100%;
    background-color: var(--bg-stage);
    color: var(--ink-primary);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
    caret-color: var(--accent-cobalt);
    scrollbar-color: var(--border-strong) var(--bg-subtle);
  }

  ::-webkit-scrollbar {
    width: 8px;
    height: 8px;
  }
  ::-webkit-scrollbar-track {
    background: var(--bg-subtle);
  }
  ::-webkit-scrollbar-thumb {
    background: var(--border-strong);
    border-radius: 4px;
  }

  :focus-visible {
    outline: 2px solid var(--accent-cobalt);
    outline-offset: 2px;
  }

  .studio-shell {
    min-height: 100vh;
    display: grid;
    grid-template-columns: 420px 1fr;
  }

  /* Left Control Ledger (Cartographic Survey Topology in Daylight Workbench Palette) */
  .ledger-rail {
    background-color: var(--bg-ledger);
    border-right: 2px solid var(--accent-cobalt);
    padding: 24px 24px 20px;
    display: flex;
    flex-direction: column;
    gap: 18px;
    height: 100vh;
    overflow-y: auto;
  }

  .header-plate {
    border-bottom: 1px solid var(--border-hairline);
    padding-bottom: 14px;
  }

  .header-plate h1 {
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: var(--ink-primary);
    line-height: 1.2;
  }

  .datum-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-variant-numeric: tabular-nums;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--accent-cobalt);
    margin-top: 6px;
  }

  .control-block {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }

  .section-heading-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-top: 2px;
  }

  .section-heading-row h2 {
    font-size: 13px;
    font-weight: 600;
    color: var(--ink-primary);
    letter-spacing: -0.01em;
  }

  .meta-readout {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-variant-numeric: tabular-nums;
    font-size: 11.5px;
    color: var(--ink-secondary);
  }

  .stock-pills {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px;
  }

  .stock-pill {
    appearance: none;
    border: 1px solid var(--border-strong);
    background-color: var(--bg-subtle);
    color: var(--ink-primary);
    padding: 8px 10px;
    font-size: 12.5px;
    font-weight: 600;
    border-radius: 6px;
    cursor: pointer;
    text-align: left;
    display: flex;
    justify-content: space-between;
    align-items: center;
    transition: background-color 140ms cubic-bezier(0.22, 1, 0.36, 1),
                border-color 140ms cubic-bezier(0.22, 1, 0.36, 1),
                color 140ms cubic-bezier(0.22, 1, 0.36, 1);
  }

  .stock-pill:hover {
    border-color: var(--accent-cobalt);
    background-color: var(--accent-cobalt-tint);
  }

  .stock-pill.active {
    background-color: var(--accent-cobalt);
    border-color: var(--accent-cobalt);
    color: #FFFFFF;
  }

  .stock-pill.span-full {
    grid-column: span 2;
  }

  .passage-textarea {
    width: 100%;
    height: 132px;
    resize: vertical;
    background-color: var(--bg-subtle);
    border: 1px solid var(--border-strong);
    border-radius: 6px;
    padding: 10px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 13px;
    line-height: 1.5;
    color: var(--ink-primary);
  }

  .ink-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 6px;
  }

  .ink-chip {
    appearance: none;
    border: 1px solid var(--border-strong);
    background-color: var(--bg-subtle);
    color: var(--ink-primary);
    padding: 7px 6px;
    border-radius: 6px;
    font-size: 11.5px;
    font-weight: 600;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 5px;
    transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
  }

  .ink-chip:hover {
    border-color: var(--accent-cobalt);
  }

  .ink-chip.active {
    background-color: var(--accent-cobalt);
    border-color: var(--accent-cobalt);
    color: #FFFFFF;
  }

  .ink-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    flex-shrink: 0;
    border: 1px solid rgba(255, 255, 255, 0.6);
  }

  /* 2x2 Tabular Calibration Matrix */
  .param-matrix {
    border-top: 1px solid var(--border-hairline);
    border-bottom: 1px solid var(--border-hairline);
    padding: 12px 0;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px 14px;
    font-variant-numeric: tabular-nums;
  }

  .param-cell {
    display: flex;
    flex-direction: column;
    gap: 5px;
  }

  .param-header {
    display: flex;
    justify-content: space-between;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 11.5px;
    color: var(--ink-secondary);
  }

  .param-header strong {
    color: var(--ink-primary);
    font-weight: 700;
  }

  .range-input {
    width: 100%;
    accent-color: var(--accent-cobalt);
    cursor: pointer;
  }

  .seed-row {
    display: flex;
    gap: 6px;
    align-items: center;
  }

  .seed-input {
    width: 100%;
    padding: 5px 8px;
    border: 1px solid var(--border-strong);
    border-radius: 4px;
    background: var(--bg-subtle);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 12px;
    color: var(--ink-primary);
  }

  .dice-btn {
    appearance: none;
    border: 1px solid var(--border-strong);
    background: var(--bg-subtle);
    color: var(--ink-primary);
    padding: 5px 8px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
  }

  .dice-btn:hover {
    border-color: var(--accent-cobalt);
    color: var(--accent-cobalt);
  }

  /* Optional Drawn Style Anchor Drawer */
  .anchor-drawer {
    border: 1px solid var(--border-hairline);
    border-radius: 6px;
    background: var(--bg-subtle);
    padding: 8px 10px;
  }

  .anchor-drawer summary {
    font-size: 12px;
    font-weight: 600;
    color: var(--ink-secondary);
    cursor: pointer;
    user-select: none;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }

  .anchor-body {
    margin-top: 10px;
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
  }
  .anchor-help {
    margin: 10px 0 0;
    color: var(--ink-secondary);
    font-size: 12px;
    line-height: 1.45;
  }
  .sample { display: grid; gap: 5px; min-width: 0; }
  .sample canvas, .sample input {
    width: 100%;
    min-width: 0;
    background: white;
    border: 1px solid var(--border-strong);
    border-radius: 4px;
  }
  .sample canvas { aspect-ratio: 1; cursor: crosshair; touch-action: none; }
  .sample input { padding: 5px; text-align: center; font-size: 14px; }
  .sample input::placeholder { color: var(--ink-muted); opacity: 1; }
  .sample button {
    background: transparent;
    color: var(--primary, #2563EB);
    padding: 4px;
    font-size: 12px;
    border: 0;
    cursor: pointer;
  }
  .sample button:disabled { color: var(--ink-muted); cursor: default; }

  .error-banner {
    display: none;
    background-color: var(--danger-bg);
    color: var(--danger-ink);
    border: 1px solid #FECACA;
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 12px;
    font-weight: 500;
  }

  .inscribe-btn {
    margin-top: auto;
    appearance: none;
    border: none;
    background-color: var(--accent-cobalt);
    color: #FFFFFF;
    padding: 13px 16px;
    border-radius: 6px;
    font-size: 14px;
    font-weight: 600;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    transition: background-color 140ms ease;
  }

  .inscribe-btn:hover {
    background-color: var(--accent-cobalt-hover);
  }

  .inscribe-btn:disabled {
    opacity: 0.65;
    cursor: wait;
  }

  /* Right Drafting Stage */
  .stage-pane {
    background-color: var(--bg-stage);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: space-between;
    padding: 20px 32px 24px;
    height: 100vh;
    overflow-y: auto;
  }

  .stage-toolbar {
    width: 100%;
    max-width: 638px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 10px;
  }

  .telemetry-strip {
    display: flex;
    gap: 14px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-variant-numeric: tabular-nums;
    font-size: 12px;
    color: var(--ink-secondary);
  }

  .telemetry-strip strong {
    color: var(--ink-primary);
  }

  .download-btn {
    appearance: none;
    border: 1px solid var(--border-strong);
    background-color: var(--bg-ledger);
    color: var(--ink-primary);
    padding: 7px 12px;
    border-radius: 6px;
    font-size: 12.5px;
    font-weight: 600;
    text-decoration: none;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    cursor: pointer;
    transition: border-color 140ms ease, color 140ms ease;
  }

  .download-btn:hover {
    border-color: var(--accent-cobalt);
    color: var(--accent-cobalt);
  }

  /* Survey Frame: Numbered Baseline Index Gutter + Preset Paper Sheet */
  .survey-frame {
    display: flex;
    align-items: stretch;
    box-shadow: 0 20px 44px rgba(15, 23, 42, 0.12);
    border-radius: 3px;
    overflow: hidden;
    background-color: var(--bg-ledger);
  }

  .index-gutter {
    width: 38px;
    background-color: var(--bg-subtle);
    border-right: 1px solid var(--accent-cobalt);
    padding-top: 63.8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-variant-numeric: tabular-nums;
    font-size: 10px;
    font-weight: 600;
    color: var(--ink-secondary);
    user-select: none;
    flex-shrink: 0;
  }

  .gutter-row {
    height: 40.77px;
    display: flex;
    align-items: flex-end;
    justify-content: flex-end;
    padding-right: 7px;
    padding-bottom: 2px;
  }

  .paper-viewport {
    width: 600px;
    height: 780px;
    position: relative;
    background-color: #FFFFFF;
  }

  #paperImage {
    width: 600px;
    height: 780px;
    display: block;
    user-select: none;
  }

  @media (max-width: 1160px) {
    .studio-shell {
      grid-template-columns: 1fr;
    }
    .ledger-rail {
      height: auto;
      border-right: none;
      border-bottom: 2px solid var(--accent-cobalt);
    }
    .stage-pane {
      height: auto;
      padding: 20px 12px 32px;
    }
    .survey-frame {
      max-width: 100%;
      overflow-x: auto;
    }
  }
</style>
</head>
<body>
  <div class="studio-shell">
    <aside class="ledger-rail" aria-label="Paper Studio Controls">
      <header class="header-plate">
        <h1>Bowhead Paper Studio</h1>
        <div class="datum-bar">
          <span>HYBRID-62 CVAE</span>
          <span id="datumTempReadout">DEFAULT TEMP: 0.45</span>
        </div>
      </header>

      <section class="control-block" aria-labelledby="stockHeading">
        <div class="section-heading-row">
          <h2 id="stockHeading">Stationery Stock Preset</h2>
          <span class="meta-readout" id="pitchReadout">7.1mm Pitch</span>
        </div>
        <div class="stock-pills" role="radiogroup" aria-label="Paper Type">
          <button type="button" class="stock-pill active" data-paper="college_ruled" data-pitch="7.1mm Pitch">
            <span>College Ruled</span>
          </button>
          <button type="button" class="stock-pill" data-paper="graph_paper" data-pitch="5.0mm Grid">
            <span>5mm Quad Graph</span>
          </button>
          <button type="button" class="stock-pill" data-paper="dot_grid" data-pitch="5.0mm Dots">
            <span>Dot Matrix Grid</span>
          </button>
          <button type="button" class="stock-pill" data-paper="legal_pad" data-pitch="8.7mm Legal">
            <span>Yellow Legal Pad</span>
          </button>
          <button type="button" class="stock-pill span-full" data-paper="archival_blank" data-pitch="Unruled Sheet">
            <span>Archival Blank Sheet</span>
          </button>
        </div>
      </section>

      <section class="control-block" aria-labelledby="passageHeading">
        <div class="section-heading-row">
          <h2 id="passageHeading">Manuscript Passage</h2>
          <span class="meta-readout" id="charCountReadout">16 Baselines</span>
        </div>
        <textarea id="passageInput" class="passage-textarea" spellcheck="false" aria-label="Manuscript text to write onto the paper">Field Observation Note 2026

Every character on this ruled sheet is synthesized locally by our 62 class Conditional VAE at default temperature 0.45.

Because the paper substrate is an exact geometric preset, switching writer seeds or ink colors keeps the rulings stationary while preserving a single coherent writer hand.</textarea>
      </section>

      <section class="control-block" aria-labelledby="inkHeading">
        <div class="section-heading-row">
          <h2 id="inkHeading">Ink Formulation</h2>
          <span class="meta-readout" id="inkHexReadout">#1B3B6F</span>
        </div>
        <div class="ink-row" role="radiogroup" aria-label="Ink Formulation">
          <button type="button" class="ink-chip active" data-ink="ballpoint_blue" data-hex="#1B3B6F">
            <span class="ink-dot" style="background:#1B3B6F"></span>
            <span>Blue</span>
          </button>
          <button type="button" class="ink-chip" data-ink="fountain_black" data-hex="#181A1F">
            <span class="ink-dot" style="background:#181A1F"></span>
            <span>Black</span>
          </button>
          <button type="button" class="ink-chip" data-ink="graphite_pencil" data-hex="#4B525E">
            <span class="ink-dot" style="background:#4B525E"></span>
            <span>Graphite</span>
          </button>
          <button type="button" class="ink-chip" data-ink="crimson_ink" data-hex="#991B1B">
            <span class="ink-dot" style="background:#991B1B"></span>
            <span>Crimson</span>
          </button>
        </div>
      </section>

      <section class="param-matrix" aria-label="Generative Calibration Matrix">
        <div class="param-cell">
          <div class="param-header">
            <span>TEMP</span>
            <strong id="tempVal">0.45</strong>
          </div>
          <input type="range" id="tempSlider" class="range-input" min="0.15" max="1.40" step="0.05" value="0.45" aria-label="Sampling Temperature">
        </div>

        <div class="param-cell">
          <div class="param-header">
            <span>CONSISTENCY</span>
            <strong id="consistencyVal">0.85</strong>
          </div>
          <input type="range" id="consistencySlider" class="range-input" min="0.00" max="1.00" step="0.05" value="0.85" aria-label="Writer Hand Consistency">
        </div>

        <div class="param-cell">
          <div class="param-header">
            <span>WRITER SEED</span>
            <strong id="seedBadge">#0042</strong>
          </div>
          <div class="seed-row">
            <input type="number" id="seedInput" class="seed-input" value="42" min="0" max="99999" aria-label="Writer Random Seed">
            <button type="button" id="randomSeedBtn" class="dice-btn">New Hand</button>
          </div>
        </div>

        <div class="param-cell">
          <div class="param-header">
            <span>KERNING</span>
            <strong id="kerningVal">+6px</strong>
          </div>
          <input type="range" id="kerningSlider" class="range-input" min="0" max="18" step="1" value="6" aria-label="Character Kerning">
        </div>
      </section>

      <details class="anchor-drawer">
        <summary>
          <span>Handwriting samples</span>
          <span id="anchorStatusLabel" class="meta-readout" aria-live="polite">Seed mode</span>
        </summary>
        <p class="anchor-help">Draw one letter or digit per box. Try a, d and m. Correct any misread character below its drawing.</p>
        <div class="anchor-body" id="samples"></div>
      </details>

      <div id="errorBanner" class="error-banner" role="alert"></div>

      <button type="button" id="inscribeBtn" class="inscribe-btn">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <path d="M12 19l7-7 3 3-7 7-3-3z"></path>
          <path d="M18 13l-1.5-7.5L2 2l3.5 14.5L13 18l5-5z"></path>
          <path d="M2 2l7.586 7.586"></path>
        </svg>
        <span id="inscribeBtnLabel">Inscribe onto Paper Sheet</span>
      </button>
    </aside>

    <main class="stage-pane" aria-label="Stationery Sheet Preview Stage">
      <div class="stage-toolbar">
        <div class="telemetry-strip">
          <span>SUBSTRATE: <strong id="stagePaperLabel">College Ruled</strong></span>
          <span>LINES: <strong id="stageLinesLabel">0 / 16</strong></span>
          <span>GLYPHS: <strong id="stageGlyphsLabel">0</strong></span>
        </div>
        <a id="downloadLink" href="/api/download-paper" download="bowhead_handwritten_sheet.png" class="download-btn">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
            <polyline points="7 10 12 15 17 10"></polyline>
            <line x1="12" y1="15" x2="12" y2="3"></line>
          </svg>
          <span>Export PNG (1360×1760)</span>
        </a>
      </div>

      <div class="survey-frame">
        <div class="index-gutter" aria-hidden="true" id="baselineGutter"></div>
        <div class="paper-viewport">
          <img id="paperImage" alt="Rendered stationery sheet with baseline-aligned CVAE handwriting" src="/api/initial-paper.png" />
        </div>
      </div>
    </main>
  </div>

  <script>
    // Populate 16 baseline index rows (01..16) aligned with the 46px logical line pitch
    const gutter = document.getElementById('baselineGutter');
    for (let i = 1; i <= 16; i++) {
      const row = document.createElement('div');
      row.className = 'gutter-row';
      row.textContent = String(i).padStart(2, '0');
      gutter.appendChild(row);
    }

    let activePaper = 'college_ruled';
    let activeInk = 'ballpoint_blue';
    let revision = 0;
    let pendingStroke;

    // Paper stock pills
    document.querySelectorAll('.stock-pill').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.stock-pill').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        activePaper = btn.dataset.paper;
        document.getElementById('pitchReadout').textContent = btn.dataset.pitch;
        document.getElementById('stagePaperLabel').textContent = btn.textContent.trim();
        renderPaperSheet();
      });
    });

    // Ink formulation chips
    document.querySelectorAll('.ink-chip').forEach((btn) => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('.ink-chip').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        activeInk = btn.dataset.ink;
        document.getElementById('inkHexReadout').textContent = btn.dataset.hex;
        renderPaperSheet();
      });
    });

    // Sliders & Seed controls
    const tempSlider = document.getElementById('tempSlider');
    const consistencySlider = document.getElementById('consistencySlider');
    const kerningSlider = document.getElementById('kerningSlider');
    const seedInput = document.getElementById('seedInput');

    tempSlider.addEventListener('input', () => {
      const v = Number(tempSlider.value).toFixed(2);
      document.getElementById('tempVal').textContent = v;
      document.getElementById('datumTempReadout').textContent = 'TEMP: ' + v;
    });
    tempSlider.addEventListener('change', renderPaperSheet);

    consistencySlider.addEventListener('input', () => {
      document.getElementById('consistencyVal').textContent = Number(consistencySlider.value).toFixed(2);
    });
    consistencySlider.addEventListener('change', renderPaperSheet);

    kerningSlider.addEventListener('input', () => {
      document.getElementById('kerningVal').textContent = '+' + kerningSlider.value + 'px';
    });
    kerningSlider.addEventListener('change', renderPaperSheet);

    seedInput.addEventListener('change', () => {
      const s = Math.max(0, parseInt(seedInput.value || '42', 10));
      seedInput.value = s;
      document.getElementById('seedBadge').textContent = '#' + String(s).padStart(4, '0');
      renderPaperSheet();
    });

    document.getElementById('randomSeedBtn').addEventListener('click', () => {
      const s = Math.floor(Math.random() * 9000) + 1;
      seedInput.value = s;
      document.getElementById('seedBadge').textContent = '#' + String(s).padStart(4, '0');
      renderPaperSheet();
    });

    const sampleStatus = document.getElementById('anchorStatusLabel');
    const samples = [1, 2, 3].map(n => {
      const slot = document.createElement('div');
      slot.className = 'sample';
      slot.innerHTML = `
        <canvas width="180" height="180" aria-label="Draw sample ${n}"></canvas>
        <input maxlength="1" placeholder="Auto" aria-label="Character for sample ${n}" autocapitalize="off" autocomplete="off" disabled>
        <button type="button" aria-label="Clear sample ${n}" disabled>Clear</button>`;
      document.getElementById('samples').appendChild(slot);
      const canvas = slot.querySelector('canvas');
      const label = slot.querySelector('input');
      const clear = slot.querySelector('button');
      const ctx = canvas.getContext('2d');
      const sample = {canvas, label, slot: n, active: false};
      ctx.fillStyle = '#fff';
      ctx.fillRect(0, 0, 180, 180);
      ctx.strokeStyle = '#0F172A';
      ctx.lineWidth = 12;
      ctx.lineCap = 'round';
      let pointer = null;
      function point(e) {
        const rect = canvas.getBoundingClientRect();
        return [(e.clientX - rect.left) * 180 / rect.width,
                (e.clientY - rect.top) * 180 / rect.height];
      }
      canvas.onpointerdown = e => {
        if (pointer !== null) return;
        clearTimeout(pendingStroke);
        revision++;
        pointer = e.pointerId;
        canvas.setPointerCapture(pointer);
        const [x, y] = point(e);
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + 0.01, y);
        ctx.stroke();
        sample.active = true;
        clear.disabled = label.disabled = false;
        label.placeholder = 'Auto';
        sampleStatus.textContent = 'Drawing…';
      };
      canvas.onpointermove = e => {
        if (pointer !== e.pointerId) return;
        ctx.lineTo(...point(e));
        ctx.stroke();
      };
      canvas.onlostpointercapture = e => {
        if (pointer !== e.pointerId) return;
        pointer = null;
        pendingStroke = setTimeout(renderPaperSheet, 550);
      };
      label.oninput = () => {
        label.value = label.value.replace(/[^A-Za-z0-9]/g, '');
        renderPaperSheet();
      };
      clear.onclick = () => {
        ctx.fillRect(0, 0, 180, 180);
        sample.active = false;
        label.value = '';
        label.placeholder = 'Auto';
        clear.disabled = label.disabled = true;
        renderPaperSheet();
      };
      return sample;
    });

    document.getElementById('inscribeBtn').addEventListener('click', renderPaperSheet);

    async function renderPaperSheet() {
      clearTimeout(pendingStroke);
      const request = ++revision;
      const active = samples.filter(s => s.active);
      sampleStatus.textContent = active.length ? 'Matching…' : 'Seed mode';
      const btn = document.getElementById('inscribeBtn');
      const btnLabel = document.getElementById('inscribeBtnLabel');
      const errBanner = document.getElementById('errorBanner');
      errBanner.style.display = 'none';
      btn.disabled = true;
      btnLabel.textContent = 'Inscribing Sheet...';

      try {
        const payload = {
          text: document.getElementById('passageInput').value,
          paper_type: activePaper,
          ink_color: activeInk,
          temperature: parseFloat(tempSlider.value),
          style_consistency: parseFloat(consistencySlider.value),
          letter_spacing: parseInt(kerningSlider.value, 10),
          seed: parseInt(seedInput.value || '42', 10),
          drawings: active.map(s => ({
            slot: s.slot, image: s.canvas.toDataURL('image/png'), character: s.label.value || null
          }))
        };

        const res = await fetch('/api/render-paper', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        if (request !== revision) return;
        if (!res.ok) {
          throw new Error(data.detail || 'Failed to render paper sheet.');
        }

        document.getElementById('paperImage').src = data.image_data_url;
        document.getElementById('downloadLink').href = data.image_data_url;
        document.getElementById('stageLinesLabel').textContent = data.lines_written + ' / 16';
        document.getElementById('stageGlyphsLabel').textContent = data.characters_written;
        if (data.overflow) {
          errBanner.textContent = "The page is full. Only the visible text will export. Shorten the passage or reduce letter spacing.";
          errBanner.style.display = 'block';
        }
        if (active.length) {
          active.forEach((s, i) => { s.label.placeholder = data.anchored_characters[i]; });
          sampleStatus.textContent = 'Using ' + data.anchored_characters.join(' · ');
        }
      } catch (err) {
        if (request !== revision) return;
        if (active.length) sampleStatus.textContent = 'Check samples';
        errBanner.textContent = err.message;
        errBanner.style.display = 'block';
      } finally {
        if (request !== revision) return;
        btn.disabled = false;
        btnLabel.textContent = 'Inscribe onto Paper Sheet';
      }
    }

    // Trigger initial telemetry sync on load
    window.addEventListener('DOMContentLoaded', () => {
      renderPaperSheet();
    });
  </script>
</body>
</html>
"""


def create_paper_studio_app(service: PaperStudioService | None = None) -> FastAPI:
    """Create the FastAPI application serving the Bowhead Paper Studio."""
    svc = service or PaperStudioService()
    app = FastAPI(title="Bowhead Paper Studio")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(content=PAPER_STUDIO_HTML)

    @app.get("/api/presets", response_class=JSONResponse)
    def list_presets() -> JSONResponse:
        return JSONResponse(
            content={
                "paper_presets": list(PAPER_PRESETS.values()),
                "ink_formulations": list(INK_FORMULATIONS.values()),
                "default_temperature": 0.45,
            }
        )

    @app.get("/api/initial-paper.png")
    def initial_paper() -> Response:
        gen = svc.get_generator()
        default_req = PaperRenderRequest()
        result = render_handwritten_paper(
            generator=gen,
            text=default_req.text,
            paper_type=default_req.paper_type,
            ink_color=default_req.ink_color,
            temperature=0.45,
            style_consistency=0.85,
            letter_spacing=6,
            seed=42,
        )
        buf = io.BytesIO()
        result.image.save(buf, format="PNG")
        png_bytes = buf.getvalue()
        svc.last_png_bytes = png_bytes
        return Response(content=png_bytes, media_type="image/png")

    @app.post("/api/render-paper", response_class=JSONResponse)
    def api_render_paper(req: PaperRenderRequest) -> JSONResponse:
        gen = svc.get_generator()
        drawings = req.drawings
        if not drawings and req.style_image_data_url:
            drawings = [Drawing(image=req.style_image_data_url)]
        anchors = []
        characters = []
        for i, drawing in enumerate(drawings, 1):
            try:
                image = _decode_data_url_to_pil(drawing.image)
                tensor = preprocess_digit_image(image).tensor
                character = drawing.character
                if not character:
                    prediction = svc.get_recognizer().predict(tensor, already_preprocessed=True)
                    character = prediction.character
                label = char_to_index(character, num_classes=gen.num_classes)
            except (ValueError, OSError) as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Clear sample {drawing.slot or i} and draw one complete letter or digit.",
                ) from exc
            anchors.append(Anchor(label, tensor))
            characters.append(character)

        try:
            rendered = render_handwritten_paper(
                generator=gen,
                text=req.text,
                paper_type=req.paper_type,
                ink_color=req.ink_color,
                temperature=req.temperature,
                style_consistency=req.style_consistency,
                letter_spacing=req.letter_spacing,
                font_size_px=req.font_size_px,
                seed=req.seed,
                anchors=anchors,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        buf = io.BytesIO()
        rendered.image.save(buf, format="PNG")
        png_bytes = buf.getvalue()
        svc.last_png_bytes = png_bytes
        b64_str = base64.b64encode(png_bytes).decode("ascii")

        return JSONResponse(
            content={
                "image_data_url": f"data:image/png;base64,{b64_str}",
                "paper_type": rendered.paper_type,
                "ink_color": rendered.ink_color,
                "lines_written": rendered.lines_written,
                "characters_written": rendered.characters_written,
                "overflow": rendered.overflow,
                "temperature": rendered.temperature,
                "style_consistency": rendered.style_consistency,
                "anchored_character": characters[0] if characters else None,
                "anchored_characters": characters,
            }
        )

    @app.get("/api/download-paper")
    def download_paper() -> Response:
        if svc.last_png_bytes is None:
            return initial_paper()
        return Response(
            content=svc.last_png_bytes,
            media_type="image/png",
            headers={
                "Content-Disposition": 'attachment; filename="bowhead_handwritten_sheet.png"'
            },
        )

    return app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for launching the Bowhead Paper Studio server."""
    parser = argparse.ArgumentParser(
        description="Launch the Bowhead Paper Studio web application."
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server bind address")
    parser.add_argument("--port", type=int, default=7861, help="Server port (default: 7861)")
    parser.add_argument("--device", type=str, default="auto", help="Compute device (auto/cuda/mps/cpu)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for ``python paper_app.py``."""
    args = parse_args(argv)
    PathConfig().ensure_dirs()
    service = PaperStudioService(device=args.device)
    app = create_paper_studio_app(service=service)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

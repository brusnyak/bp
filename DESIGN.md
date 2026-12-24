# DESIGN.md — Real-Time Speech Translation Visual System

Single source of truth for every UI surface (`home`, `live-speech`, `models`, `listen`, `room`, `test-stt`, `extra/*`, PWA).

## Core Principles
- **Lingonberry & Navy House Palette**: Warm stone light canvas (`#FAFAF9`) with crisp white surfaces (`#FFFFFF`), paired with **Lingonberry (`#C41E3A` light / `#FF7A8A` dark)** primary accents and **FEI Navy (`#0A1C4F`)** technical chrome, code blocks, PiP captions, and browser `theme-color`. Dark mode uses warm plum-black (`#141214` / `#1E1B1F`).
- **Hairline Hierarchy**: Cards and panels use `1px solid var(--bp-hairline)` (`#E7E5E4` light, `#3A3538` dark) with zero drop shadows on containers, zero gradient backgrounds, and zero thick left-border accents.
- **Quantized Spacing & Breathing Room**: Strict 4 px spacing grid (`--bp-s1` to `--bp-s12`), generous card padding (`1.5rem`), and wide section gutters (`--bp-s8`).
- **Typographic Discipline**: Clean geometric sans (`Montserrat`, self-hosted) at weights `400`, `500`, and `600` (`tabular-nums` exclusively for latency figures and counters).
- **Minimal Motion & Honest Status**: No scroll opacity fades, no decorative pulsing dots; status indicator dots reflect live connection/streaming state (`data-state="live"`).

## Token Reference (`ui/tokens.css` & `ui/global-styles.css`)

| Role | Variable | Light | Dark |
|---|---|---|---|
| Canvas Background | `--bp-bg` / `--background-color-start` | `#FAFAF9` | `#141214` |
| Elevated Surface | `--bp-surface` / `--surface-color` | `#FFFFFF` | `#1E1B1F` |
| Subtle Surface | `--bp-bg-subtle` / `--soft-gray` | `#F3F2F0` | `#282429` |
| Primary Ink | `--bp-text` / `--text-color` | `#1C1917` | `#F5F5F4` |
| Muted Ink | `--bp-muted` / `--secondary-color` | `#57534E` | `#A8A29E` |
| Hairline Border | `--bp-hairline` / `--border-color` | `#E7E5E4` | `#3A3538` |
| Primary Accent | `--bp-accent` / `--primary-color` | `#C41E3A` | `#FF7A8A` |
| Technical Navy / Chrome | `--dark-blue` / `theme-color` | `#0A1C4F` | `#0A1C4F` |
| Success / Warn / Danger | `--bp-success` / `--bp-warning` / `--bp-danger` | `#15803D` / `#92400E` / `#B91C1C` | `#4ADE80` / `#FBBF24` / `#F87171` |

## Navigation & First-Run Flow
- **One-Time Setup -> Straight to Live**: First visits redirect `/` and `/ui/home/home.html` to `/ui/models/models.html?onboarding=1` until `bp.deviceCalibration.v1` is saved in `localStorage`. Recurring launches open `/ui/live-speech/live.html` directly. Overview stays accessible at `/ui/home/home.html?view=home`.
- **Consistent Header & Footer**: Brand links to `/ui/home/home.html?view=home`; primary navigation lists `Live speech`, `Presentation`, `Room`, and `Setup & Models`.
- **Languages**: Loaded dynamically via `/api/capabilities` -> `ui/shared/caps.js` -> `ui/shared/lang-picker.js` and rendered via `Intl.DisplayNames` with `translate="no"`.


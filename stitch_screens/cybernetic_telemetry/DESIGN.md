---
name: Cybernetic Telemetry
colors:
  surface: '#0f131e'
  surface-dim: '#0f131e'
  surface-bright: '#353945'
  surface-container-lowest: '#0a0e19'
  surface-container-low: '#171b27'
  surface-container: '#1b1f2b'
  surface-container-high: '#262a36'
  surface-container-highest: '#313441'
  on-surface: '#dfe2f2'
  on-surface-variant: '#bbc9cf'
  inverse-surface: '#dfe2f2'
  inverse-on-surface: '#2c303c'
  outline: '#859399'
  outline-variant: '#3c494e'
  surface-tint: '#47d6ff'
  primary: '#a5e7ff'
  on-primary: '#003543'
  primary-container: '#00d2ff'
  on-primary-container: '#00566a'
  inverse-primary: '#00677f'
  secondary: '#f5fff4'
  on-secondary: '#00391f'
  secondary-container: '#16ff9e'
  on-secondary-container: '#007243'
  tertiary: '#ffd3d4'
  on-tertiary: '#68001a'
  tertiary-container: '#ffabaf'
  on-tertiary-container: '#a1002d'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#b6ebff'
  primary-fixed-dim: '#47d6ff'
  on-primary-fixed: '#001f28'
  on-primary-fixed-variant: '#004e60'
  secondary-fixed: '#56ffa8'
  secondary-fixed-dim: '#00e38b'
  on-secondary-fixed: '#002110'
  on-secondary-fixed-variant: '#00522f'
  tertiary-fixed: '#ffdada'
  tertiary-fixed-dim: '#ffb3b6'
  on-tertiary-fixed: '#40000c'
  on-tertiary-fixed-variant: '#920028'
  background: '#0f131e'
  on-background: '#dfe2f2'
  surface-variant: '#313441'
typography:
  headline-xl:
    fontFamily: Space Grotesk
    fontSize: 40px
    fontWeight: '700'
    lineHeight: 48px
    letterSpacing: -0.02em
  headline-xl-mobile:
    fontFamily: Space Grotesk
    fontSize: 30px
    fontWeight: '700'
    lineHeight: 38px
    letterSpacing: -0.01em
  headline-lg:
    fontFamily: Space Grotesk
    fontSize: 28px
    fontWeight: '600'
    lineHeight: 36px
    letterSpacing: -0.01em
  headline-lg-mobile:
    fontFamily: Space Grotesk
    fontSize: 22px
    fontWeight: '600'
    lineHeight: 30px
    letterSpacing: -0.005em
  headline-md:
    fontFamily: Space Grotesk
    fontSize: 20px
    fontWeight: '600'
    lineHeight: 28px
  title-sm:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '600'
    lineHeight: 24px
  body-lg:
    fontFamily: Inter
    fontSize: 15px
    fontWeight: '400'
    lineHeight: 22px
  body-md:
    fontFamily: Inter
    fontSize: 13px
    fontWeight: '400'
    lineHeight: 18px
  body-sm:
    fontFamily: Inter
    fontSize: 11px
    fontWeight: '400'
    lineHeight: 16px
  label-lg:
    fontFamily: JetBrains Mono
    fontSize: 13px
    fontWeight: '500'
    lineHeight: 18px
    letterSpacing: 0.04em
  label-md:
    fontFamily: JetBrains Mono
    fontSize: 11px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: 0.06em
  label-sm:
    fontFamily: JetBrains Mono
    fontSize: 9px
    fontWeight: '600'
    lineHeight: 12px
    letterSpacing: 0.08em
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  gutter: 1rem
  gutter-desktop: 1.5rem
  margin: 1rem
  margin-desktop: 2rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 0.75rem
  space-lg: 1.25rem
  space-xl: 2rem
---

## Brand & Style

This design system expresses high-stakes security observability, tactical clarity, and machine intelligence. The aesthetic merges precision cybersecurity tooling with hyper-functional spatial computing: deep nocturnal navy canvases, razor-sharp technical boundaries, semi-transparent frosted HUD surfaces, and crisp telemetry displays.

The interface serves Tier-3 SOC analysts, site reliability engineers, and tactical surveillance operators. It must evoke absolute situational control, instantaneous recognition of state changes, and military-grade confidence. Visual elements prioritize information density without cognitive clutter, using directional lighting, luminous data conduits, and acute terminal styling.

## Colors

The palette is engineered for prolonged operation in dim SOC control rooms while commanding immediate optical focus to critical alerts.

- **Primary (`#00D2FF`)**: Electric Blue. Reserved for active targeting streams, live telemetry markers, focus rings, primary actions, and system connectivity indicators.
- **Secondary (`#00FF9D`)**: Neon Mint. Signals nominal operation, authorized biometric validation, stable node connectivity, and real-time detection confirmations.
- **Tertiary (`#FF3B5C`)**: Breach Crimson. Allocated exclusively to intrusion breaches, sensor blindspots, weapon detection alerts, and killswitch commands. Pair with an ambient amber (`#FFB800`) for predictive anomaly states.
- **Neutral (`#090D18`)**: Deep Void Navy. Forms the absolute zero canvas background, graduated to `#151C2C` for ambient glass card surfaces and `#1D263B` for elevated operational modals.

Use pure white (`#F0F4FC`) for primary dynamic telemetry figures, and soft steel (`#687799`) for structural labels and dormant states.

## Typography

Typography enforces a strict taxonomy:
- **Headlines (Space Grotesk)**: Geometric, technical, and engineered. Conveys architectural command across viewport headers, module frames, and metric groupings.
- **Body (Inter)**: High legibility at compact sizes for operational reports, security protocol readouts, and multi-tenant entity descriptions.
- **Data & Telemetry (JetBrains Mono)**: Monospaced numeric alignment for coordinates, timestamps (UTC/Zulu), network bandwidth, frame rates, bounding vector confidence ratings, and cryptographic hash logs.

All telemetry and metadata labels must be rendered in uppercase with positive letter tracking to enhance scan speed under emergency triage scenarios.

## Layout & Spacing

The layout is built on a tight, high-density 12-column responsive fluid grid optimized for multi-display operations:

- **Desktop (1440px+)**: 12-column framework with 24px (`gutter-desktop`) gutters and 32px (`margin-desktop`) outer padding. Supports persistent 4-stream camera arrays alongside real-time anomaly telemetry logs.
- **Tablet (768px - 1439px)**: 8-column layout with 16px (`gutter`) gutters and 24px canvas margins. Side-docked inspector collapses into an overlay slide-panel.
- **Mobile (< 768px)**: 4-column single-stream stack with 16px margins. Primary surveillance views prioritize live single-channel scrubbers above log cards.

Component layout adopts a compact baseline where micro-spaces (`space-xs`, `space-sm`) drive dense cluster alignments (e.g., node ping badges next to channel names), while `space-md` acts as standard structural padding inside tactical panels.

## Elevation & Depth

Visual hierarchy does not use soft diffuse lighting or daytime drop-shadows; it is defined by luminous layered translucency and directional light grazing:

- **Base Layer (Surface 0)**: Pure `#090D18` with an optional 32px-spaced subtle isometric grid overlay drawn at 3% white opacity.
- **Tactile Cards (Surface 1)**: Backdrop-blur of `16px`, fill of `rgba(21, 28, 44, 0.70)`, framed with an inner top-edge highlight using a linear gradient: `1px solid linear-gradient(180deg, rgba(0, 210, 255, 0.25) 0%, rgba(255, 255, 255, 0.04) 40%, rgba(0, 0, 0, 0) 100%)`.
- **Floating Modals & Tactical Overlays (Surface 2)**: Backdrop-blur of `24px`, fill of `rgba(29, 38, 59, 0.85)`, framed by `1px solid rgba(0, 210, 255, 0.40)` with a directional perimeter neon wash: `0 0 24px rgba(0, 210, 255, 0.15)`.
- **Alert States (Priority Elevation)**: Replaces border highlights with `#FF3B5C` glow pulses (`box-shadow: 0 0 20px rgba(255, 59, 92, 0.35)`), creating an instantaneous perceptual jump forward on the z-axis.

## Shapes

The design system employs controlled, low-radius geometric forms (`roundedness: 1`, 4px default) to communicate cybernetic rigidity, technical durability, and dense alignment.

- Base containers, camera feeds, and card surfaces use `0.25rem` (4px).
- Larger modal surfaces and floating HUD controllers use `0.5rem` (8px).
- Bounding-box detection reticles utilize `0px` sharp corners with explicit 2px L-shaped perimeter corner notches to signify AI-locked coordinates.
- Fully rounded pills (`9999px`) are forbidden except for micro live status pings (e.g., flashing REC beacons).

## Components

### Buttons
- **Primary Cyber Action**: High-contrast electric blue fill (`#00D2FF`) with ink-black text (`#090D18`), `Space Grotesk` Medium 13px, 4px border-radius, horizontal padding of 16px, vertical 8px. Hover state activates an outer cyan luminescence (`0 0 16px rgba(0, 210, 255, 0.5)`).
- **Secondary Ghost**: Transparent background, `1px solid rgba(255, 255, 255, 0.12)`, text `#F0F4FC`. Hover transitions border to `rgba(0, 210, 255, 0.6)` and background to `rgba(0, 210, 255, 0.08)`.
- **Destructive/Override**: Dark crimson surface (`rgba(255, 59, 92, 0.15)`), `1px solid #FF3B5C`, text `#FF3B5C`.

### Chips & Telemetry Badges
- Displayed in `JetBrains Mono` 11px with strict uppercase tracking.
- Composed of a faint background tint (10% opacity of state color), an outer 1px hairline border, and a 6px glowing status dot.
- Nominal status: `#00FF9D`; Threat alert: `#FF3B5C`; System sync: `#00D2FF`.

### Lists & Event Logs
- Flat, dense tabular styling with alternating rows utilizing zero background or 2% white hover sweeps.
- Separated by hairlines (`rgba(255, 255, 255, 0.06)`).
- Time stamps formatted strictly as `HH:mm:ss:SSS` aligned right in monospaced muted blue.

### Checkboxes & Radio Buttons
- Custom square components with 2px corner radii. Border `1px solid rgba(255, 255, 255, 0.25)` on `#151C2C`.
- Checked state triggers `#00D2FF` fill with an inner black micro-check or cyan crosshair reticle.

### Input Fields & Search Bars
- Background `rgba(15, 22, 36, 0.8)`, border `1px solid rgba(255, 255, 255, 0.1)`.
- Active focus state sharpens border to `#00D2FF` with an inner shadow and 8px light dispersion.
- Placeholder text styled with muted steel blue (`#4C5B7C`) in `JetBrains Mono`.

### Cards & HUD Modules
- Built on `Surface 1` glassmorphic standards.
- Header bars include modular corner accents or integrated signal meters (e.g., `FPS: 60.0`, `LATENCY: 12ms`).

### Live Bounding Boxes & AI Reticles
- Video feed overlays rendered with dynamic SVG paths: 1px hairline cyan or red borders, framed with 6px distinct corner brackets.
- Affixed floating micro-label chips displaying entity class (`PERSON_01`, `VEHICLE_A`) and inference confidence percentages (`98.4%`) with solid backing to preserve legibility against rapid video movement.
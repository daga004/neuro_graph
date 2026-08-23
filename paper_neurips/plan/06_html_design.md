# 06 — HTML Design Plan (paper.html artifact)

Subject: a kill-gated measurement program that maps WHERE structure beats
dense. Identity = cartography of a research frontier: survey map, legend,
boundary lines, provenance stamps. Not a landing page — a paper with a
map-maker's visual language. One aesthetic risk: the hero is the map itself.

## Color (tokens; light-first, full 3-state theming)

| Token | Light | Dark | Role |
|---|---|---|---|
| --ground | #f5f7f4 | #10161a | chart paper (cool, green-blue bias) |
| --ink | #1b2420 | #d9e2dc | body text |
| --faint | #5c6b64 | #8fa098 | captions, rules, contour lines |
| --accent | #2b5d8c | #7fb0d8 | contour blue: links, figure strokes |
| --win | #1a7f37 | #4ec46a | CONFIRMED territory |
| --kill | #b3261c | #e5695f | KILLED territory |
| --hyp | #a15c07 | #d99a3d | HYPOTHESIS / edge cases |

Semantic (win/kill/hyp) ≠ accent. Neutrals hue-biased toward accent, never
pure grey. body background = var(--ground) explicit. Bare :root = light;
@media dark guarded :root:not([data-theme="light"]); :root[data-theme="dark"]
repeats. No color defined only inside media/[data-theme] blocks.

## Type (Google Fonts only, real fallbacks)

- Display: **Besley** 700/800 (sturdy Clarendon — engraved survey-map plates;
  not Inter/Space-Grotesk/Fraunces default). Headings text-wrap: balance.
- Body: **Source Serif 4** 400/600, ~66ch measure, 1.65 line-height.
- Data/utility: **IBM Plex Mono** 400/500 — every number, step-ID, table,
  axis label; tabular-nums. Uppercase eyebrows letter-spaced 0.08em.

Scale: 13/15/17(body)/21/28/40/56. Fallbacks: Georgia serif stack; ui-monospace.

## Layout

Single-column paper (~68ch) on chart-paper ground; figures break out to
~1080px. Left margin on wide screens: sticky mini-TOC styled as map legend
(§ + C/H/K color keys). Hero: full-width stylized SVG "boundary map" —
green/red/amber territories with the four boundary lines labeled — doubles
as F1; title set over it like a map cartouche (bordered box, small-caps
subtitle). Section eyebrows = grid references ("§3 · POSITIVE ARTIFACTS").

## Signature devices

- **Claim chips:** every claim carries C/H/K pill (legend colors). KILLED
  gets equal typographic weight — rendered as stamped border pill.
- **Provenance stamps:** every number wrapped in <span class=prov
  title="step887, 3 seeds">…</span> — dotted underline, mono, hover = step ID.
- **Honesty boxes:** bordered inset (dashed --faint border) for the linear
  probe anchor, FLOPs triple-accounting, KD asymmetry.
- **Charts:** hand-written inline SVG, currentColor + tokens, 1–2KB each
  (F3 Pareto, F4 crossover, F5 energy, F6 bit-cliff, F8 waterfall).
  Mermaid native for F2 pipeline + F7 timeline (F1 replaced by hero SVG).
- Tables: overflow-x:auto wrappers, tabular-nums, row hover.

## Motion / a11y

Single orchestrated moment: hero map territories fade-in once on load
(CSS only). No scroll effects. prefers-reduced-motion: none. Visible focus
rings (--accent). No emoji section markers.

## Size budget

Target ≤120KB total: no rasters, no chart libs, SVG hand-authored, fonts via
Google CSS link (2 families' weights trimmed). Mermaid only if net-cheaper
than two hand SVGs — else hand-draw F2/F7 too.

## Artifact metadata

Title: "The Price of Structure". Favicon: 🗺️. Description: "A measured map
of when sparse, structured, and multiply-free layers beat dense ones — 943+
experiments, four falsified frontiers, kill-gate methodology."

## Anti-default check (skill mandate)

Rejected: cream+serif+terracotta (ground is cool green-grey, accent contour
blue); purple gradient hero (hero = data map); Inter/Space Grotesk (Besley/
Source Serif/Plex Mono); emoji markers (grid-reference eyebrows); centered
everything (asymmetric legend margin); rounded-card grids (paper + inset
boxes, square corners with hairline borders).

# Figures

The qualitative figures of the paper — Fig. 4 and Figs. 7–15 — are rendered
by `notebooks/01_qualitative_analysis_colab.ipynb`. The pre-registered scene,
crop box, pixels, bands and claim set live in
`configs/qualitative/figure_specs.yaml`. Section VI of the manuscript
requires that this file is committed before any figure is rendered.

## Numbering

IEEE numbers figures by first citation. Fig. 15 is cited before Fig. 6 in the
text, so the `.docx` renumbers Fig. 15 to its citation order. The numbers in
file names follow this corrected order.

## Pre-registered Fig. 9 pixels

Rule 1 of Sec. VI says Fig. 9 must name its pixels. They are:

- p1: chart, red patch (row 180, col 120)
- p2: stuffed toy, fur (row 220, col 240)
- p3: background, flat (row 50, col 50)
- p4: shadow edge (row 300, col 300)

## Generated vs embedded

- `figures/manuscript_v15_round4/` — bytes of the images embedded in the v15
  `.docx`, plus their SHA-256 manifest.
- `figures/generated/` — new PNG + PDF + JSON sidecar written by the notebook
  in paper mode; each JSON holds the spec SHA-256, the git commit and the
  SHA-256 of every input array.

`scripts/verify_figures.py` checks that the figures embedded in the final
`.docx` equal the hashes in `figures/manuscript_v15_round4/SHA256SUMS`.

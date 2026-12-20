# Release checklist for v1.0-paper

Tick each box before tagging v1.0 and before pushing the manuscript to IEEE.

## Code and data

- [ ] All 229 files present at the paths listed in `docs/FILES.md`.
- [ ] `scripts/check_release.py` reports 0 missing of 22 promises.
- [ ] `data/checksums/raw_sha256.txt` and `processed_sha256.txt` committed.
- [ ] Every baseline submodule pinned; SHAs written in `docs/BASELINES.md`.
- [ ] All `splits/*.json` populated; `splits/degradation_seeds.json` committed.
- [ ] `configs/qualitative/figure_specs.yaml` has every TODO filled.

## Algorithmic fixes required by the manuscript

- [ ] FFT operator path for U1 (anisotropic PSF) and U2 (defocus disk) implemented
      and tested; `tests/test_operators.py` covers both.
- [ ] τ(c) wording: code uses the c-quantile; manuscript sentence corrected.
- [ ] Pavia U train / calibration / test counts consistent: 1,800 / 200 / 40,776.
- [ ] Table X-c uses SAM* (substituted-vector angle); manuscript note added.
- [ ] EnMAP + Sentinel-2 model training data stated (`icvl_arad1k`).

## Figures

- [ ] Eight flagged figures regenerated from real outputs; captions, alt text,
      and Sec. VI text match them.
- [ ] Fig. 9 lists its four pixels in both the spec and the caption.
- [ ] Fig. 15 renumbered to its citation order.
- [ ] 29 rows of the claims check PASS against the final tables.

## Statistics

- [ ] Wilcoxon + Holm run in `scripts/stats_tests.py` with the committed
      headline config; p-values match Table V-A.

## Release

- [ ] Weights and result arrays deposited on Zenodo; DOI added to
      `README.md`, `CITATION.cff` and the manuscript Acknowledgment.
- [ ] Licence chosen (`LICENSE.md`).
- [ ] Funding and AI-use disclosure filled in the Acknowledgment.
- [ ] Repository URL in the Acknowledgment matches the GitHub URL.
- [ ] `scripts/verify_figures.py` on the final `.docx` returns 0.
- [ ] `v1.0-paper` git tag pushed.
- [ ] Repository made public.

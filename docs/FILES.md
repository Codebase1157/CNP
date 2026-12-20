# File index

A one-line purpose for every file of the repository, grouped by top-level
folder, as laid out in the repository plan.

## Root (10 files)

| File | Purpose |
|------|---------|
| `README.md` | overview, Colab badge, quick start, notes on the arrays shipped in the release |
| `CHANGELOG.md` | what changed between versions |
| `CITATION.cff` | citation metadata; DOI added on the v1.0 tag |
| `LICENSE.md` | MIT licence |
| `Makefile` | `make test \| selftest \| data \| train \| baselines \| calibrate \| infer \| tables \| figures \| verify \| release` |
| `environment.yml` | conda environment (PyTorch + CUDA 12.1) |
| `requirements.txt` | pip dependencies |
| `pyproject.toml` | pip install -e . |
| `.gitignore` | git ignore list |
| `.gitattributes` | Git LFS entries for figures and split archives |

## `.github/`

| File | Purpose |
|------|---------|
| `.github/workflows/ci.yml` | pytest + notebook self-test on every push |

## `cnpfusion/` — library

| File | Purpose |
|------|---------|
| `cnpfusion/__init__.py` | top-level package |
| `cnpfusion/ops/__init__.py` | re-exports |
| `cnpfusion/ops/spatial.py` | A, A†, PSF + FFT path for U1 / U2 |
| `cnpfusion/ops/spectral.py` | P, P†, null basis Q, SRF loader |
| `cnpfusion/ops/nullspace.py` | Z_r Eq. 6, Pi_N Eq. 7, dim N Eq. 9 |
| `cnpfusion/ops/noise_aware.py` | Eqs. 11-13 WLS + CG, MAD / NNLS noise levels |
| `cnpfusion/wavelets/__init__.py` | re-exports |
| `cnpfusion/wavelets/haar.py` | Haar DWT / IDWT (torch), Prop. 2 |
| `cnpfusion/models/__init__.py` | re-exports |
| `cnpfusion/models/embeddings.py` | time + condition encoders |
| `cnpfusion/models/hssa.py` | HSSA block |
| `cnpfusion/models/velocity_net.py` | U-shaped wavelet Transformer velocity field |
| `cnpfusion/flow/__init__.py` | re-exports |
| `cnpfusion/flow/matching.py` | Eqs. 15-17 |
| `cnpfusion/flow/reflow.py` | reflow |
| `cnpfusion/flow/distill.py` | T = 50 → 4 distillation |
| `cnpfusion/flow/sampler.py` | Eq. 19 Euler sampler |
| `cnpfusion/calibration/__init__.py` | re-exports |
| `cnpfusion/calibration/crc.py` | λ̂ Eq. 23, coverage, MIW |
| `cnpfusion/calibration/weighted.py` | Eq. 26 + KDE weights |
| `cnpfusion/calibration/sam_bound.py` | Eq. 25 |
| `cnpfusion/calibration/abstention.py` | Eq. 27, τ(c), risk-coverage |
| `cnpfusion/metrics/__init__.py` | re-exports |
| `cnpfusion/metrics/reference.py` | PSNR, SSIM, SAM, ERGAS |
| `cnpfusion/metrics/noref.py` | D_λ, D_S, QNR |
| `cnpfusion/metrics/uncertainty.py` | Eq. 20, sparsification/AUSE, ρ |
| `cnpfusion/data/__init__.py` | re-exports |
| `cnpfusion/data/datasets.py` | readers → (H, W, C) .npy |
| `cnpfusion/data/degrade.py` | degradation sampler D, U1-U6 |
| `cnpfusion/data/patches.py` | training/calibration patches |
| `cnpfusion/stats/__init__.py` | re-exports |
| `cnpfusion/stats/tests.py` | Wilcoxon, Holm, bootstrap CI |
| `cnpfusion/viz/__init__.py` | figure helpers |

## `configs/` — every setting cited in the paper

21 baseline configs, 11 data configs, 8 degradation configs, 4 calibration
configs, 8 training configs, 2 downstream configs, 1 model config
(`cnp_fusion.yaml`), 1 qualitative spec (`figure_specs.yaml`) and 1 stats
config (`headline_tests.yaml`).

## `scripts/`

Entry points: `calibrate.py`, `check_release.py`, `downstream_classify.py`,
`enmap_loo.py`, `eval_tables.py`, `extract_docx_figures.py`, `hash_tree.py`,
`infer.py`, `make_quantitative_figures.py`, `make_release.py`,
`make_splits.py`, `render_qualitative.sh`, `run_unseen.py`, `stats_tests.py`,
`train_baseline.py`, `train_cnp_fusion.py`, `verify_figures.py`, plus
`scripts/data/` (download, SRFs, prepare) and `scripts/supp/` (coverage
variance, scene-level calibration, SVD null basis).

## `notebooks/`

`01_qualitative_analysis_colab.ipynb` renders Fig. 4 and Figs. 7-15 and runs
the 29-claim check.

## `tests/`

`conftest.py`, `test_contract.py`, `test_crc.py`, `test_figure_specs.py`,
`test_nullspace.py`, `test_operators.py`, `test_prop2_haar.py`.

## `data/`

`data/raw/`, `data/processed/`, `data/srf/`, `data/checksums/`.

## `splits/`

Twelve JSON files, one per dataset plus `degradation_seeds.json`.

## `results/`

Twelve CSVs matching Tables IV-XII and `SHA256SUMS`.

## `figures/`

`figures/manuscript_v15_round4/{SHA256SUMS, MANIFEST.json}` for the embedded
images of the v15 docx, and `figures/generated/` for the Colab outputs.

## `baselines/`

20 wrappers under `wrappers/` and submodules under `third_party/`.

## `supplementary/`

Place for the promised supplementary PDF (`.gitkeep` for now).

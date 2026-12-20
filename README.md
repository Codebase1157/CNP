# CNP-Fusion

**Conformal Null-space Projection for Hyperspectral–Multispectral Image Fusion**

Official repository for the paper *"CNP-Fusion: Calibrated Null-space Projection with Flow Matching for Hyperspectral–Multispectral Image Fusion"*.

[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](notebooks/01_qualitative_analysis_colab.ipynb)
[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.1-ee4c2c.svg)](https://pytorch.org/)

.

---

## Quick start

```bash
git clone https://github.com/<user>/CNP-Fusion.git
cd CNP-Fusion
conda env create -f environment.yml
conda activate cnpfusion
pip install -e .
make selftest
```

`make selftest` runs the unit tests plus the notebook self-test mode (42–48 s on 2 CPU cores) and reproduces every published table from the shipped stand-in arrays.

## Make targets

| Target       | What it does                                                             |
|--------------|--------------------------------------------------------------------------|
| `make test`     | `pytest` on `tests/`                                                   |
| `make selftest` | notebook self-test mode, no data required                              |
| `make data`     | download and prepare every dataset (needs the links in `docs/DATASETS.md`) |
| `make train`    | train CNP-Fusion on the eight training configs                         |
| `make baselines`| train / wrap every baseline                                            |
| `make calibrate`| run split-CP and weighted-CP to pick λ̂                                |
| `make infer`    | render K = 16 samples, posterior mean, sample standard deviation       |
| `make tables`   | rebuild Tables IV–XII                                                  |
| `make figures`  | render Figs. 4, 7–15 at 600 dpi                                        |
| `make verify`   | SHA-256 of embedded figures vs `figures/manuscript_v15_round4/SHA256SUMS` |
| `make release`  | `scripts/check_release.py` + `scripts/make_release.py`                 |

## Repository layout (one-line summary)

```
cnpfusion/   the library (operators, flow matching, calibration, metrics)
configs/     every YAML setting cited in the paper (Tables II, III, V, VI, VII, X, XII)
scripts/     pipeline entry points called by the Makefile
notebooks/   the Colab notebook that renders Figs. 4, 7–15 and checks 29 claims
tests/       unit tests for Prop. 1, Cor. 1, Prop. 2, Eq. 23 coverage, operators
splits/      JSON lists of every training / calibration / test image, plus seeds
results/     CSVs behind every table and raw per-image logs
figures/     generated figures and SHA-256 of every embedded image of the .docx
data/        raw / processed / SRF folders (users fill them) + checksums
baselines/   wrappers for the 18 methods compared in Tables IV–VIII and X–XI
docs/        data contract, manuscript-promise ledger, release checklist
```

A one-line purpose for every one of the 229 files is in `docs/FILES.md`.

## Reproducing a single table

```bash
# Table IV, CAVE
python scripts/eval_tables.py --table IV --dataset cave --out results/tables/table_IV_cave.csv
# Table V, Wilcoxon + Holm
python scripts/stats_tests.py --config configs/stats/headline_tests.yaml --out results/tables/table_V-A_wilcoxon.csv
# Table IX, uncertainty
python scripts/eval_tables.py --table IX --out results/tables/table_IX_uncertainty.csv
```

Each script prints its SHA-256 and git commit SHA to `results/logs/` on exit.

## Reproducing a figure

Open `notebooks/01_qualitative_analysis_colab.ipynb`, set `MODE = "paper"` in cell 0, and run all. In `MODE = "selftest"` the notebook renders the same plots from the stand-ins without touching the data folders.

## Citation

```bibtex
@article{cnp_fusion_2026,
  title   = {CNP-Fusion: Calibrated Null-space Projection with Flow Matching for Hyperspectral--Multispectral Image Fusion},
  author  = {Anonymous},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026}
}
```

See `CITATION.cff`; the Zenodo DOI will be added on the v1.0 tag.

## Licence

See `LICENSE.md`.

# Manuscript promises

v15 of the manuscript points readers to the code, the supplementary material,
or the released logs 22 times. Each promise maps to a file below;
`scripts/check_release.py` fails while any of these is missing.

| #  | Where in the paper                       | File                                                |
|----|------------------------------------------|-----------------------------------------------------|
| 1  | Sec. II: comparison matrix               | `docs/BASELINES.md`                                 |
| 2  | Sec. III-A: operator definitions         | `cnpfusion/ops/`                                    |
| 3  | Prop. 1 and Cor. 1                       | `scripts/supp/svd_null_basis.py`, `tests/test_nullspace.py` |
| 4  | Prop. 2 (Haar)                           | `cnpfusion/wavelets/haar.py`, `tests/test_prop2_haar.py` |
| 5  | Eq. 11–13 noise-aware CG                 | `cnpfusion/ops/noise_aware.py`                      |
| 6  | Eq. 15–17 flow matching                  | `cnpfusion/flow/matching.py`                        |
| 7  | Eq. 19 sampler                           | `cnpfusion/flow/sampler.py`                         |
| 8  | Eq. 20 uncertainty                       | `cnpfusion/metrics/uncertainty.py`                  |
| 9  | Eq. 23 split CP                          | `cnpfusion/calibration/crc.py`                      |
| 10 | Eq. 25 SAM bound                         | `cnpfusion/calibration/sam_bound.py`                |
| 11 | Eq. 26 weighted CP                       | `cnpfusion/calibration/weighted.py`                 |
| 12 | Eq. 27 selective prediction              | `cnpfusion/calibration/abstention.py`               |
| 13 | Table III settings                       | `configs/model/cnp_fusion.yaml`                     |
| 14 | Tables IV–VIII quantitative              | `results/tables/table_IV_cave.csv`, …               |
| 15 | Table V-A Wilcoxon + Holm                | `results/tables/table_V-A_wilcoxon.csv`             |
| 16 | Table IX uncertainty                     | `results/tables/table_IX_uncertainty.csv`           |
| 17 | Table X Houston / Potsdam                | `results/tables/table_X_houston.csv`, `table_X-b_potsdam.csv` |
| 18 | Table X-c EnMAP LOO                       | `results/tables/table_X-c_loo.csv` via `scripts/enmap_loo.py` |
| 19 | Table XI Pavia U selective                | `results/tables/table_XI_paviaU.csv`                |
| 20 | Table XII ablation                        | `results/tables/table_XII_ablation.csv`             |
| 21 | Figs. 4, 7–15                             | `figures/generated/` via the Colab notebook         |
| 22 | Checkpoints and logs                      | `checkpoints/SHA256SUMS`, `results/SHA256SUMS`      |

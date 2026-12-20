# Tables

Every table of the manuscript maps to a CSV under `results/tables/`. The CSVs
are rebuilt by `scripts/eval_tables.py --all`; aggregation and p-value
correction are deterministic given the per-image JSON logs in
`results/logs/`.

| Table in paper | CSV                                     | Script                                  |
|----------------|------------------------------------------|------------------------------------------|
| IV (CAVE)      | `table_IV_cave.csv`                     | `scripts/eval_tables.py --table IV`      |
| V (KAIST)      | `table_V_kaist.csv`                     | `scripts/eval_tables.py --table V`       |
| V-A (Wilcoxon) | `table_V-A_wilcoxon.csv`                | `scripts/stats_tests.py`                 |
| VI (Harvard, ARAD) | `table_VI_harvard_arad.csv`         | `scripts/eval_tables.py --table VI`      |
| VII (airborne) | `table_VII_airborne.csv`                | `scripts/eval_tables.py --table VII`     |
| VIII (U1–U6)   | `table_VIII_unseen.csv`                 | `scripts/eval_tables.py --table VIII`    |
| IX (uncert.)   | `table_IX_uncertainty.csv`              | `scripts/eval_tables.py --table IX`      |
| X (Houston)    | `table_X_houston.csv`                   | `scripts/eval_tables.py --table X`       |
| X-b (Potsdam)  | `table_X-b_potsdam.csv`                 | `scripts/eval_tables.py --table X-b`     |
| X-c (EnMAP LOO)| `table_X-c_loo.csv`                     | `scripts/enmap_loo.py`                   |
| XI (Pavia U)   | `table_XI_paviaU.csv`                   | `scripts/eval_tables.py --table XI`      |
| XII (ablation) | `table_XII_ablation.csv`                | `scripts/eval_tables.py --table XII`     |

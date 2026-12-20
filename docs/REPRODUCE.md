# Reproducing CNP-Fusion end to end

This walks through every step from a fresh clone to the final tables and
figures. The timings are on a single NVIDIA A100 40 GB (training), an 8-core
desktop CPU (calibration, analysis), and a 2-core Colab CPU (notebook
self-test).

## 1. Install

```bash
git clone https://github.com/<user>/CNP-Fusion.git
cd CNP-Fusion
conda env create -f environment.yml
conda activate cnpfusion
pip install -e .
```

## 2. Self-test (no data)

```bash
make selftest
pytest -ra -q
python scripts/eval_tables.py --all
```

`make selftest` runs end-to-end in 42–48 s on 2 CPU cores and produces
byte-identical PNG and PDF across runs.

## 3. Download datasets

```bash
python scripts/data/download_all.py            # prints URLs; downloads need licence click-through
python scripts/data/get_srfs.py                # SRF .npy per sensor
python scripts/data/prepare_all.py             # convert to (H, W, C) .npy
python scripts/make_splits.py                  # commit splits/*.json
```

## 4. Train

```bash
# one configuration per dataset or dataset pair, 300k iters each
for cfg in configs/train/*.yaml; do
  python scripts/train_cnp_fusion.py --config "$cfg"
done
# baselines in parallel
for cfg in configs/baselines/*.yaml; do
  python scripts/train_baseline.py --config "$cfg"
done
```

Approximate budget: 1,540 A100 40 GB GPU-hours across the eight configs and
three seeds (Table III).

## 5. Calibrate and infer

```bash
for cfg in configs/calibration/*.yaml; do
  python scripts/calibrate.py --config "$cfg"
done
python scripts/infer.py --config configs/model/cnp_fusion.yaml
```

## 6. Tables

```bash
python scripts/eval_tables.py --all
python scripts/stats_tests.py --config configs/stats/headline_tests.yaml
python scripts/enmap_loo.py
```

## 7. Figures

Open `notebooks/01_qualitative_analysis_colab.ipynb`, set `MODE = "paper"`
in cell 0, and run all. 600-dpi PNG + PDF land in `figures/generated/` with a
JSON sidecar per figure.

```bash
bash scripts/render_qualitative.sh paper
```

## 8. Verify and release

```bash
python scripts/verify_figures.py --docx <final_manuscript>.docx
python scripts/hash_tree.py --root results/tables  --out results/SHA256SUMS
python scripts/hash_tree.py --root figures/generated --out figures/generated/SHA256SUMS
python scripts/check_release.py            # must report 0 missing
```

Deposit `checkpoints/` and `results/` on Zenodo; copy the DOI into
`README.md`, `CITATION.cff`, and the paper's Acknowledgment; tag v1.0-paper;
make the repository public.

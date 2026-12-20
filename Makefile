.PHONY: help test selftest data train baselines calibrate infer tables figures verify release clean

PY ?= python
NOTEBOOK = notebooks/01_qualitative_analysis_colab.ipynb

help:
	@echo "CNP-Fusion make targets"
	@echo "  test        pytest on tests/"
	@echo "  selftest    notebook self-test mode, no data required"
	@echo "  data        download and prepare every dataset"
	@echo "  train       train CNP-Fusion on the eight training configs"
	@echo "  baselines   train or wrap every baseline"
	@echo "  calibrate   run split-CP and weighted-CP to pick lambda-hat"
	@echo "  infer       render K=16 samples, posterior mean, sample std"
	@echo "  tables      rebuild Tables IV-XII"
	@echo "  figures     render Figs. 4, 7-15 at 600 dpi"
	@echo "  verify      SHA-256 of embedded figures vs manifest"
	@echo "  release    scripts/check_release.py + scripts/make_release.py"

test:
	$(PY) -m pytest -ra -q

selftest:
	bash scripts/render_qualitative.sh selftest

data:
	$(PY) scripts/data/download_all.py
	$(PY) scripts/data/get_srfs.py
	$(PY) scripts/data/prepare_all.py

train:
	for cfg in configs/train/*.yaml; do \
	  $(PY) scripts/train_cnp_fusion.py --config $$cfg ; \
	done

baselines:
	for cfg in configs/baselines/*.yaml; do \
	  $(PY) scripts/train_baseline.py --config $$cfg ; \
	done

calibrate:
	for cfg in configs/calibration/*.yaml; do \
	  $(PY) scripts/calibrate.py --config $$cfg ; \
	done

infer:
	$(PY) scripts/infer.py --config configs/model/cnp_fusion.yaml

tables:
	$(PY) scripts/eval_tables.py --all

figures:
	bash scripts/render_qualitative.sh paper

verify:
	$(PY) scripts/verify_figures.py

release:
	$(PY) scripts/check_release.py
	$(PY) scripts/make_release.py

clean:
	rm -rf build dist *.egg-info .pytest_cache .coverage htmlcov
	find . -type d -name __pycache__ -exec rm -rf {} +

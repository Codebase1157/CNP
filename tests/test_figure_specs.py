"""The figure spec must list every claim the Colab notebook re-checks."""
from __future__ import annotations

from pathlib import Path

import yaml

SPEC = Path("configs/qualitative/figure_specs.yaml")


def test_spec_has_every_figure_key() -> None:
    cfg = yaml.safe_load(SPEC.read_text())
    figs = cfg["figures"]
    for key in ["fig4_harvard_grid", "fig7_cave_r4", "fig8_paviaC_r8",
                "fig9_cave_posterior", "fig10_kaist_r8",
                "fig11_houston2018_qnr", "fig12_potsdam_enmap_s2",
                "fig13_unseen_u1_u6", "fig14_uncertainty_sparsification",
                "fig15_selective_prediction_paviaU"]:
        assert key in figs, key


def test_fig9_has_named_pixels() -> None:
    cfg = yaml.safe_load(SPEC.read_text())
    px = cfg["figures"]["fig9_cave_posterior"]["pixels"]
    assert len(px) == 4
    for p in px:
        assert "name" in p and "row" in p and "col" in p and "label" in p


def test_claims_cover_29_rows() -> None:
    cfg = yaml.safe_load(SPEC.read_text())
    assert len(cfg["claims"]) == 29

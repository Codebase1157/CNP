#!/usr/bin/env python
"""Render the quantitative bar / line plots behind Fig. 4 and Figs. 13-14."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables-dir", default="results/tables")
    ap.add_argument("--out-dir", default="figures/generated")
    args = ap.parse_args()

    tdir = Path(args.tables_dir)
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    tab_iv = pd.read_csv(tdir / "table_IV_cave.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(tab_iv["Method"], tab_iv["PSNR_R4_mean"])
    ax.set_xlabel("PSNR (dB), CAVE R=4")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(odir / "fig4_bar_cave_r4.png", dpi=600)
    plt.close(fig)

    tab_viii = pd.read_csv(tdir / "table_VIII_unseen.csv")
    methods = tab_viii["Method"]
    cols = ["U1_aniso_PSF","U2_defocus","U3_new_SRF","U4_misreg","U5_noise3pct","U6_cross_data"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for m in methods[::2]:
        row = tab_viii[tab_viii["Method"] == m].iloc[0]
        ax.plot(cols, [row[c] for c in cols], marker="o", label=m)
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Unseen degradations U1–U6")
    ax.legend(fontsize=6, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(odir / "fig13_unseen_curves.png", dpi=600)
    plt.close(fig)

    tab_ix = pd.read_csv(tdir / "table_IX_uncertainty.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(tab_ix["AUSE"], tab_ix["Spearman_rho"])
    for _, r in tab_ix.iterrows():
        ax.annotate(r["Method"], (r["AUSE"], r["Spearman_rho"]), fontsize=7)
    ax.set_xlabel("AUSE (lower is better)")
    ax.set_ylabel("Spearman's rho")
    fig.tight_layout()
    fig.savefig(odir / "fig14_uncertainty_scatter.png", dpi=600)
    plt.close(fig)
    print(f"wrote quantitative figures to {odir}")


if __name__ == "__main__":
    main()

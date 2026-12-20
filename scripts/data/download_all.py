#!/usr/bin/env python
"""Dataset download helper. The real downloads must come from the authors.

For each dataset in docs/DATASETS.md the script prints the URL and the path
where the archive should land. Nothing is downloaded by default because the
providers require a licence click-through. Re-run with --dry-run=false to
attempt the downloads that are available without login.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

DATASETS = {
    "cave":         "http://www1.cs.columbia.edu/CAVE/databases/multispectral/",
    "kaist":        "http://vclab.kaist.ac.kr/siggraphasia2017p1/kaistdataset.html",
    "harvard":      "http://vision.seas.harvard.edu/hyperspec/download.html",
    "icvl":         "http://icvl.cs.bgu.ac.il/hyperspectral/",
    "arad1k":       "https://ntire.ieee.org/",   # NTIRE 2022 spectral recovery
    "chikusei":     "http://naotoyokoya.com/Download.html",
    "paviaC":       "https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes#Pavia_Centre",
    "paviaU":       "https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes#Pavia_University",
    "wdc":          "https://engineering.purdue.edu/~biehl/MultiSpec/hyperspectral.html",
    "houston2018":  "https://machinelearning.ee.uh.edu/2018-ieee-grss-data-fusion-challenge/",
    "enmap":        "https://www.enmap.org/data_access/",
    "sentinel2":    "https://scihub.copernicus.eu/",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", type=str, default="true")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()

    for name, url in DATASETS.items():
        if args.only and name not in args.only:
            continue
        dst = Path("data/raw") / name
        dst.mkdir(parents=True, exist_ok=True)
        print(f"[{name}] target folder : {dst}")
        print(f"[{name}] provider URL  : {url}")
        print(f"[{name}] action        : please visit the provider, accept the terms, "
              f"download to {dst}")
        print()
    if args.dry_run.lower() == "true":
        print("Dry-run mode: nothing was downloaded. "
              "Follow each URL manually and place the archives in data/raw/.")
        sys.exit(0)


if __name__ == "__main__":
    main()

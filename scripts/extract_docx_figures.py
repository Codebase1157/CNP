#!/usr/bin/env python
"""Pull every image in the manuscript .docx and record its SHA-256.

Word keeps the raw PNG bytes only when "Do not compress images in file" is
ticked (File -> Options -> Advanced). The SHA-256 list this script writes
must equal figures/manuscript_v15_round4/SHA256SUMS; verify_figures.py
checks the equality.
"""
from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", required=True)
    ap.add_argument("--out-dir", default="figures/manuscript_v15_round4/_extracted")
    ap.add_argument("--sums", default="figures/manuscript_v15_round4/SHA256SUMS")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sums = Path(args.sums)
    with zipfile.ZipFile(args.docx) as z, sums.open("w") as sf:
        names = sorted(n for n in z.namelist() if n.startswith("word/media/"))
        for n in names:
            data = z.read(n)
            base = Path(n).name
            (out / base).write_bytes(data)
            sf.write(f"{hashlib.sha256(data).hexdigest()}  {base}\n")
            print(f"wrote {out/base}")
    print(f"wrote {sums}")


if __name__ == "__main__":
    main()

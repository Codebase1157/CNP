#!/usr/bin/env python
"""Check that every embedded figure of the manuscript .docx has the SHA-256 recorded in the manifest."""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default=None, help="path to the final .docx; default: look in current folder")
    ap.add_argument("--sums", default="figures/manuscript_v15_round4/SHA256SUMS")
    args = ap.parse_args()

    sums = Path(args.sums)
    if not sums.exists():
        print(f"missing manifest: {sums}")
        return 1
    expected = {}
    for line in sums.read_text().splitlines():
        if not line.strip():
            continue
        h, name = line.split(None, 1)
        expected[name.strip()] = h.strip()

    docx = args.docx or next(Path(".").glob("*.docx"), None)
    if docx is None:
        print("no .docx found; nothing to verify")
        return 0

    with zipfile.ZipFile(docx) as z:
        media = [n for n in z.namelist() if n.startswith("word/media/")]
        ok = 0
        for m in media:
            name = Path(m).name
            data = z.read(m)
            h = hashlib.sha256(data).hexdigest()
            want = expected.get(name)
            if want is None:
                print(f"  EXTRA: {name}")
                continue
            if want == h:
                ok += 1
            else:
                print(f"  MISMATCH: {name}: got {h[:12]}... want {want[:12]}...")
    print(f"figures verified: {ok}/{len(expected)}")
    return 0 if ok == len(expected) else 2


if __name__ == "__main__":
    sys.exit(main())

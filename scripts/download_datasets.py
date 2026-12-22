#!/usr/bin/env python3
"""Dataset download helper for MAESTRO v3.0.0 and E-GMD (Magenta).

Usage:
  python3 scripts/download_datasets.py --dataset maestro --dest data/maestro --dry-run
  python3 scripts/download_datasets.py --dataset egmd --dest data/egmd --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

DATASETS = {
    "maestro": {
        "name": "MAESTRO v3.0.0 (MIDI-only metadata & MIDI archive)",
        "url": "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/maestro-v3.0.0-midi.zip",
        "approx_size": "~58 MB (full audio+MIDI is ~101 GB)",
        "note": "For CPU/laptop prototyping, start with MIDI-only; use full zip on Colab/high-disk server.",
    },
    "egmd": {
        "name": "E-GMD v1.0.0 (MIDI-only)",
        "url": "https://storage.googleapis.com/magentadata/datasets/e-gmd/v1.0.0/e-gmd-v1.0.0-midi.zip",
        "approx_size": "~120 MB (full audio is ~27 GB)",
        "note": "Contains 43,000+ drum recordings across 43 kits. Full WAV zip is best fetched on GPU/Colab.",
    },
}

USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(dataset_key: str, dest: Path, dry_run: bool) -> None:
    info = DATASETS[dataset_key]
    dest.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(dest).free / (1024 ** 3)
    print(f"Dataset: {info['name']}")
    print(f"URL:     {info['url']}")
    print(f"Size:    {info['approx_size']}")
    print(f"Free:    {free_gb:.2f} GB on {dest}")
    print(f"Note:    {info['note']}")
    if dry_run:
        print("[dry-run] Skipping download.")
        return

    out_file = dest / Path(info["url"]).name
    req = urllib.request.Request(info["url"], headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req) as resp, out_file.open("wb") as f:
        shutil.copyfileobj(resp, f)
    print(f"Saved:   {out_file} ({out_file.stat().st_size / (1024**2):.2f} MB)")
    print(f"SHA256:  {sha256_file(out_file)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MAESTRO / E-GMD datasets")
    parser.add_argument("--dataset", choices=list(DATASETS.keys()), required=True)
    parser.add_argument("--dest", type=Path, default=Path("data"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    download(args.dataset, args.dest, args.dry_run)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Get the 198-record dataset that the baseline scripts read (about 30 MB).

The data is not in this repo. This script rebuilds data/combined/ from the HuggingFace
dataset: dataset.json plus the original image files. The baseline scripts call it for you.
An existing data/combined/ is never changed.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "combined"
SOURCE = "ritaban-b/mmrag-eval"
# The version the published results were computed on, so later dataset releases don't change them.
REVISION = "v0.2.1"


def ensure_data(
    target: Path = DATA_DIR, source: str = SOURCE, revision: Optional[str] = REVISION
) -> None:
    """Create target from the HuggingFace dataset unless it is already there."""
    if (target / "dataset.json").exists():
        return
    if target.exists():
        raise SystemExit(f"{target} exists but has no dataset.json. Move it away and try again.")

    from datasets import Image, load_dataset

    print(f"Fetching {source} from HuggingFace into {target} ...")
    ds = load_dataset(source, split="train", revision=revision)
    ds = ds.cast_column("image", Image(decode=False))  # keep the original file contents

    # Build in a temporary folder, so an interrupted run leaves no half-filled target behind.
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(tempfile.mkdtemp(prefix="combined-partial-", dir=target.parent))
    try:
        (partial / "images").mkdir()
        records = []
        for row in ds:
            name = Path(row["image_filename"]).name
            (partial / "images" / name).write_bytes(row.pop("image")["bytes"])
            records.append({**row, "image_path": f"data/combined/images/{name}"})
        (partial / "dataset.json").write_text(
            json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        partial.chmod(0o755)  # mkdtemp makes private folders
        partial.rename(target)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise


if __name__ == "__main__":
    ensure_data()
    print(f"Ready: {DATA_DIR}")

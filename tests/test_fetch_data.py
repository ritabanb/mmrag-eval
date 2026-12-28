"""The script that rebuilds data/combined for the baseline scripts, run on a local dataset."""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from fetch_data import ensure_data  # noqa: E402


@pytest.fixture
def source(tmp_path, monkeypatch) -> tuple[str, bytes]:
    import datasets

    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "hf_cache")
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buffer, format="PNG")
    folder = tmp_path / "source"
    folder.mkdir()
    row = {
        "id": "mmrag-v0-001",
        "query": "What is shown?",
        "image": {"bytes": buffer.getvalue(), "path": "a b.png"},
        "image_filename": "a b.png",
        "reference_answer": "A red square.",
        "grounding_labels": ["data/combined/images/a b.png"],
        "category": "neural_networks",
    }
    ds = datasets.Dataset.from_list([row]).cast_column("image", datasets.Image())
    ds.to_parquet(folder / "train-00000-of-00001.parquet")
    return str(folder), buffer.getvalue()


def test_writes_the_layout_the_baseline_scripts_read(tmp_path, source):
    folder, image = source
    target = tmp_path / "repo" / "data" / "combined"
    ensure_data(target, source=folder, revision=None)

    (record,) = json.loads((target / "dataset.json").read_text(encoding="utf-8"))
    assert record["image_path"] == "data/combined/images/a b.png"
    assert record["grounding_labels"] == [record["image_path"]]
    assert record["category"] == "neural_networks"
    assert "image" not in record
    assert (target / "images" / "a b.png").read_bytes() == image


def test_leaves_existing_data_alone(tmp_path):
    target = tmp_path / "combined"
    target.mkdir()
    (target / "dataset.json").write_text("[]")
    ensure_data(target, source="does/not/exist", revision=None)
    assert [p.name for p in target.iterdir()] == ["dataset.json"]


def test_refuses_to_mix_with_an_incomplete_folder(tmp_path, source):
    target = tmp_path / "combined"
    (target / "images").mkdir(parents=True)
    with pytest.raises(SystemExit, match="dataset.json"):
        ensure_data(target, source=source[0], revision=None)

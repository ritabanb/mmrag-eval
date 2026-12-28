"""Dataset loaders, run against real files and the real datasets library."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from PIL import Image

from mmrag_eval import evaluate, load_from_hf, load_from_json

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# load_from_json
# ---------------------------------------------------------------------------

RECORD = {
    "query": "What is shown?",
    "image_path": "images/a.png",
    "reference_answer": "A chart.",
    "grounding_labels": ["images/a.png"],
}


def _write_json(tmp_path, records) -> Path:
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


class TestLoadFromJson:
    def test_loads_the_sample_dataset_in_this_repo(self, monkeypatch):
        monkeypatch.chdir(REPO_ROOT)  # its image paths are relative to the repo root
        samples = load_from_json("data/sample/dataset.json")
        assert len(samples) == 50
        assert all(Path(s.image_path).is_file() for s in samples)
        assert all(s.grounding_labels == [s.image_path] for s in samples)

    def test_missing_field_error_names_the_record_and_the_field(self, tmp_path):
        incomplete = {k: v for k, v in RECORD.items() if k != "reference_answer"}
        path = _write_json(tmp_path, [RECORD, incomplete])
        with pytest.raises(ValueError, match=r"record 1 .*reference_answer"):
            load_from_json(path)


# ---------------------------------------------------------------------------
# load_from_hf
# ---------------------------------------------------------------------------

def _png(color) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(buffer, format="PNG")
    return buffer.getvalue()


RED, BLUE = _png("red"), _png("blue")


def _row(filename: str, image: bytes, labels: list[str]) -> dict:
    """A row laid out like ritaban-b/mmrag-eval: an embedded image and no image_path."""
    return {
        "id": filename,
        "query": "What is shown?",
        "image": {"bytes": image, "path": filename},
        "image_filename": filename,
        "reference_answer": "A chart.",
        "grounding_labels": labels,
    }


@pytest.fixture
def make_dataset(tmp_path, monkeypatch):
    """Write splits as parquet, the way they are stored on the Hub, and return the folder."""
    import datasets

    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "hf_cache")

    def make(name="dataset", **splits) -> str:
        folder = tmp_path / name
        folder.mkdir()
        for split, rows in splits.items():
            ds = datasets.Dataset.from_list(rows)
            if "image" in ds.column_names:
                ds = ds.cast_column("image", datasets.Image())
            ds.to_parquet(folder / f"{split}-00000-of-00001.parquet")
        return str(folder)

    return make


class TestLoadFromHfEmbeddedImages:
    def test_image_paths_are_files_with_the_original_bytes(self, make_dataset):
        dataset = make_dataset(
            train=[
                _row("red one.png", RED, ["data/combined/images/red one.png"]),
                _row("blue.png", BLUE, ["data/combined/images/blue.png"]),
            ]
        )
        samples = load_from_hf(dataset, split="train")
        assert [Path(s.image_path).name for s in samples] == ["red one.png", "blue.png"]
        assert [Path(s.image_path).read_bytes() for s in samples] == [RED, BLUE]

    def test_labels_are_the_image_paths_so_retrieval_scores_count(self, make_dataset):
        dataset = make_dataset(
            train=[
                _row("red.png", RED, ["data/combined/images/red.png"]),
                _row("blue.png", BLUE, ["data/combined/images/blue.png", "other/red.png"]),
            ]
        )
        red, blue = samples = load_from_hf(dataset, split="train")
        assert red.grounding_labels == [red.image_path]
        assert blue.grounding_labels == [blue.image_path, red.image_path]

        results = evaluate(
            samples,
            retrieved_images=[[red.image_path], [blue.image_path, red.image_path]],
            generated_answers=["A chart.", "A chart."],
            grounding_fn=lambda image_path, text: 0.5,
        )
        assert results["aggregated"]["recall_at_k"] == 1.0

    def test_label_without_an_image_is_an_error(self, make_dataset):
        dataset = make_dataset(train=[_row("red.png", RED, ["images/missing.png"])])
        with pytest.raises(ValueError, match="missing.png"):
            load_from_hf(dataset, split="train")

    def test_label_that_matches_two_different_images_is_an_error(self, make_dataset):
        dataset = make_dataset(
            train=[_row("a.png", RED, ["images/a.png"]), _row("a.png", BLUE, ["images/a.png"])]
        )
        with pytest.raises(ValueError, match="a.png"):
            load_from_hf(dataset, split="train")

    def test_same_image_in_two_records_is_fine(self, make_dataset):
        rows = [_row("a.png", RED, ["images/a.png"]), _row("a.png", RED, ["images/a.png"])]
        first, second = load_from_hf(make_dataset(train=rows), split="train")
        assert first.image_path == second.image_path

    def test_changed_image_is_not_served_from_an_earlier_load(self, make_dataset):
        old = make_dataset("old", train=[_row("a.png", RED, ["images/a.png"])])
        new = make_dataset("new", train=[_row("a.png", BLUE, ["images/a.png"])])
        (before,), (after,) = load_from_hf(old), load_from_hf(new)
        assert Path(before.image_path).read_bytes() == RED
        assert Path(after.image_path).read_bytes() == BLUE

    def test_filename_cannot_escape_the_cache(self, make_dataset, tmp_path):
        dataset = make_dataset(train=[_row("../../../../evil.png", RED, ["evil.png"])])
        (sample,) = load_from_hf(dataset, split="train")
        assert (tmp_path / "hf_cache") in Path(sample.image_path).resolve().parents


class TestLoadFromHfImagePathColumn:
    def test_paths_and_labels_are_unchanged(self, make_dataset):
        (sample,) = load_from_hf(make_dataset(test=[{**RECORD, "id": "x"}]), split="test")
        assert sample.image_path == "images/a.png"
        assert sample.grounding_labels == ["images/a.png"]

    def test_missing_column_error_names_it(self, make_dataset):
        row = {k: v for k, v in RECORD.items() if k != "query"}
        with pytest.raises(ValueError, match="query"):
            load_from_hf(make_dataset(train=[row]), split="train")

    def test_no_image_column_at_all_is_a_clear_error(self, make_dataset):
        row = {k: v for k, v in RECORD.items() if k != "image_path"}
        with pytest.raises(ValueError, match="image_path"):
            load_from_hf(make_dataset(train=[row]), split="train")


class TestLoadFromHfDefaultSplit:
    def _split(self, name):
        return [{**RECORD, "query": name}]

    def test_uses_the_only_split(self, make_dataset):
        (sample,) = load_from_hf(make_dataset(train=self._split("from train")))
        assert sample.query == "from train"

    def test_still_prefers_test_when_there_is_one(self, make_dataset):
        dataset = make_dataset(train=self._split("from train"), test=self._split("from test"))
        (sample,) = load_from_hf(dataset)
        assert sample.query == "from test"

    def test_asks_when_the_choice_is_ambiguous(self, make_dataset):
        dataset = make_dataset(train=self._split("a"), validation=self._split("b"))
        with pytest.raises(ValueError, match="train.*validation"):
            load_from_hf(dataset)

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping, Optional


@dataclass
class MMRagSample:
    query: str
    image_path: str
    reference_answer: str
    grounding_labels: list[str]


_REQUIRED_FIELDS = [field.name for field in fields(MMRagSample)]


def _to_sample(record: Mapping[str, Any], source: str) -> MMRagSample:
    """Build a sample from the required fields of record, ignoring any others."""
    missing = [name for name in _REQUIRED_FIELDS if name not in record]
    if missing:
        raise ValueError(f"{source} is missing required field(s): {', '.join(missing)}")
    return MMRagSample(**{name: record[name] for name in _REQUIRED_FIELDS})


def load_from_hf(path_or_name: str, split: Optional[str] = None) -> list[MMRagSample]:
    """
    Load from a HuggingFace dataset.

    Required columns: query, reference_answer, grounding_labels, and one of
      - image_path: used as it is, along with grounding_labels.
      - image: images embedded in the dataset. Each one is saved as a file in the
        HuggingFace datasets cache, and image_path is the path of that file. Each entry in
        grounding_labels is matched to an image by file name (image_filename, if there is
        such a column) and replaced with the same path, so labels, image_path and the paths
        your retriever returns can be compared directly.

    split: defaults to "test" if the dataset has it, otherwise to its only split.
    """
    from datasets import load_dataset

    ds = load_dataset(path_or_name, split=split)
    if split is None:
        ds = _default_split(ds, path_or_name)

    if "image_path" in ds.column_names:
        ds = ds.select_columns([name for name in _REQUIRED_FIELDS if name in ds.column_names])
        return [_to_sample(row, f"{path_or_name}: record {i}") for i, row in enumerate(ds)]
    if "image" in ds.column_names:
        return _load_embedded_images(ds, path_or_name)
    raise ValueError(
        f"{path_or_name} needs an image_path column or an embedded image column; "
        f"its columns are: {', '.join(ds.column_names)}"
    )


def load_from_json(path: str | Path) -> list[MMRagSample]:
    """
    Load from a local JSON file: a list of objects with the four required fields.
    Other fields are ignored. Relative image paths are relative to the working directory.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [_to_sample(item, f"{path}: record {i} (from 0)") for i, item in enumerate(data)]


def _default_split(splits, dataset_name: str):
    if "test" in splits:
        return splits["test"]
    if len(splits) == 1:
        return next(iter(splits.values()))
    raise ValueError(f"{dataset_name} has several splits; pass split= one of: {', '.join(splits)}")


def _load_embedded_images(ds, dataset_name: str) -> list[MMRagSample]:
    import datasets

    cache_dir = Path(datasets.config.HF_DATASETS_CACHE) / "mmrag_eval_images"
    # decode=False gives the original file contents, so nothing is re-encoded.
    ds = ds.cast_column("image", datasets.Image(decode=False))

    image_paths: list[str] = []
    paths_by_name: dict[str, set[str]] = {}
    for i, row in enumerate(ds):
        image = row["image"] or {}
        name = _file_name(row.get("image_filename") or image.get("path") or "")
        if image.get("bytes") is not None and name not in ("", ".", ".."):
            image_path = _save_image(image["bytes"], name, cache_dir)
        elif image.get("path") and os.path.isfile(image["path"]):
            image_path = image["path"]
        else:
            raise ValueError(f"{dataset_name}: record {i} has no usable image and file name")
        image_paths.append(image_path)
        paths_by_name.setdefault(name, set()).add(image_path)

    samples = []
    for i, row in enumerate(ds.remove_columns("image")):
        source = f"{dataset_name}: record {i}"
        sample = _to_sample({**row, "image_path": image_paths[i]}, source)
        sample.grounding_labels = [
            _path_for_label(label, paths_by_name, source) for label in sample.grounding_labels
        ]
        samples.append(sample)
    return samples


def _file_name(path: str) -> str:
    return re.split(r"[\\/]", path)[-1]


def _save_image(data: bytes, name: str, cache_dir: Path) -> str:
    """
    Save an image once and return its path. The folder is named after the contents, so a file
    that exists is always the right one, even after the dataset changes.
    """
    path = cache_dir / hashlib.sha256(data).hexdigest()[:16] / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename, so an interrupted run cannot leave half an image behind.
        partial = path.with_name(uuid.uuid4().hex)
        partial.write_bytes(data)
        os.replace(partial, path)
    return str(path)


def _path_for_label(label: str, paths_by_name: dict[str, set[str]], source: str) -> str:
    # A label that matches no file would make every retrieval score 0 without any warning.
    matches = paths_by_name.get(_file_name(label), set())
    if len(matches) != 1:
        problem = "matches several different images" if matches else "matches no image"
        raise ValueError(f"{source}: grounding label {label!r} {problem} in this dataset")
    return next(iter(matches))

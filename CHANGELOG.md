# Changelog

## 0.2.0 (unreleased)

### Fixed

- CLIP scoring works on transformers 5, which a plain `pip install mmrag-eval` installs. transformers 4 still works, and both give the same scores.
- CLIP scoring no longer crashes on text over 77 tokens. Long text is split into chunks of similar size and the chunk scores are averaged. This affects 137 of the 198 reference answers in our dataset. Scores for text that already fit are unchanged.
- `load_from_hf("ritaban-b/mmrag-eval")` works. Embedded images are saved as files in the HuggingFace datasets cache, and `image_path` and `grounding_labels` point to the same files. Datasets with an `image_path` column load as before.
- `load_from_json` ignores extra fields, so `data/sample/dataset.json` loads. A missing required field gives an error that names the record and the field.
- The baseline scripts run from a fresh clone. They download the dataset from HuggingFace if `data/combined/` is missing.

### Changed

- `load_from_hf` without `split` uses the `test` split if there is one, as before, and otherwise the only split.

### Added

- The `baseline` extra: `pip install "mmrag-eval[baseline]"`.

### Documentation

- `grounding_fidelity` scores the answer against the labeled image, not the retrieved images. The README said otherwise. The metric itself has not changed.
- The dataset has 198 records: the first 50 were reviewed by hand, and the full set was checked by two models.
- The quickstart runs as written.

## 0.1.0 (2026-06-04)

- First release.

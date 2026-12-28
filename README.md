# mmrag-eval

[![CI](https://github.com/ritabanb/mmrag-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/ritabanb/mmrag-eval/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/ritabanb/mmrag-eval/pulls)

📝 **Blog post:** [Beyond Text: Why Multimodal RAG Needs Its Own Evaluation Benchmark](https://medium.com/@ritabanb/beyond-text-why-multimodal-rag-needs-its-own-evaluation-benchmark-639d05a9762f)

**mmrag-eval** is an open-source benchmark for evaluating the grounding quality of multimodal Retrieval-Augmented Generation (RAG) systems — measuring not just whether a system retrieves the right images, but whether its generated answers faithfully reflect what the correct image shows.

---

## Problem Statement

Multimodal RAG systems retrieve images to ground their responses, but standard benchmarks only measure answer correctness against a reference string. This leaves two critical failure modes undetected:

1. **Hallucination** — answers that are plausible but not supported by the image.
2. **Redundancy** — retrieval pipelines that pad results with near-duplicate images, inflating apparent recall while reducing evidence diversity.

mmrag-eval provides three independent, composable metrics that together give a principled grounding score for any multimodal RAG system.

---

## Dataset

A dataset of 198 annotated image–query pairs is available on HuggingFace:

```python
from datasets import load_dataset
dataset = load_dataset("ritaban-b/mmrag-eval", split="train")
```

→ [ritaban-b/mmrag-eval on HuggingFace](https://huggingface.co/datasets/ritaban-b/mmrag-eval)

The first 50 records were manually reviewed by the author. The full set of 198 was checked by two models (Claude Haiku 4.5 and GPT-4o-mini), not by hand.
See the [dataset card](https://huggingface.co/datasets/ritaban-b/mmrag-eval) for schema, category breakdown, and annotation quality notes.

---

## Metrics

### 1. Grounding Fidelity (`grounding_fidelity`)

Measures how well a generated answer matches the sample's labeled image (`image_path`) rather than being hallucinated. It does not look at the images your system retrieved, so a bad retrieval does not lower this score; use `retrieval_quality` for that. Computes cosine similarity between normalized CLIP image and text feature vectors, shifted from [−1, 1] to [0, 1]. The raw `logits_per_image` output is intentionally not used — it is scaled by ~100 and would saturate the score.

**Long answers:** CLIP reads at most 77 tokens at once (about 50 words). Longer text is split into chunks of similar size, between words where possible, and the score is the mean of the chunk scores, so the whole answer counts. Text that fits in one chunk is scored as is.

**Reference answer comparison:** pass an optional `reference_answer` to also receive `relative_fidelity` — the ratio of the generated answer's grounding score to the reference answer's grounding score. Returns 0.0 when the reference answer's own fidelity is zero.

**Hook for GPT-4V:** pass a custom `grounding_fn(image_path, text) -> float` to replace CLIP with any vision-language judge.

### 2. Retrieval Quality (`retrieval_quality`)

Measures the standard IR effectiveness of the image retrieval step using binary relevance (each retrieved image is either a ground-truth match or not):

- **nDCG@K** — normalized Discounted Cumulative Gain at K: rewards retrieving relevant images at higher ranks. Ideal DCG is computed over min(|relevant|, K) positions.
- **Recall@K** — fraction of ground-truth relevant images recovered in the top-K results.

### 3. Diversity (`diversity`)

Scores retrieval pipelines on visual variety using perceptual hashing (pHash). Two images are near-duplicates when their Hamming distance is below a configurable threshold (default: 10). The score is `1 − duplicate_pairs / total_pairs` across all pairwise comparisons, in [0, 1]: 1.0 when every pair is distinct, 0.0 when every pair is a duplicate. Returns 1.0 by definition when 0 or 1 images are retrieved.

---

## Quickstart

```bash
pip install mmrag-eval
```

```python
from mmrag_eval import evaluate, load_from_hf

# The first two records of the benchmark dataset (downloads about 30 MB the first time).
samples = load_from_hf("ritaban-b/mmrag-eval")[:2]

# Replace these with your system's output: ranked image paths and one answer per sample.
first, second = samples[0].image_path, samples[1].image_path
retrieved_images = [
    [first, second],  # the right image is ranked first
    [first, second],  # the right image is ranked second
]
generated_answers = [
    "The four stages are input, feature learning, flattening and classification.",
    "The diagram shows a convolutional neural network that ends in fully connected layers.",
]

results = evaluate(
    samples=samples,
    retrieved_images=retrieved_images,
    generated_answers=generated_answers,
    k=5,
)

print(results["aggregated"])
# Rounded:
# {
#   "grounding_fidelity": 0.65,
#   "reference_fidelity": 0.66,
#   "relative_fidelity": 1.0,
#   "ndcg_at_k": 0.82,
#   "recall_at_k": 1.0,
#   "diversity_score": 1.0,
#   "num_samples": 2
# }
```

The default scoring model, `openai/clip-vit-base-patch32`, is downloaded on first use (about 600 MB).

To evaluate your own data, build the samples yourself:

```python
from mmrag_eval import MMRagSample

samples = [
    MMRagSample(
        query="What is shown in the diagram?",
        image_path="images/fig1.png",
        reference_answer="A flowchart depicting the training pipeline.",
        grounding_labels=["images/fig1.png"],  # relevant images for this query
    )
]
```

Retrieved images are matched to `grounding_labels` by comparing the path strings, so write both the same way.

### CLI

From a clone of this repo:

```bash
python scripts/run_eval.py dataset.json \
  --retrieved retrieved.json \
  --answers answers.json \
  --k 5 \
  --output results.json
```

---

## Dataset Format

JSON list of objects with four required fields. Any other fields are ignored.

```json
[
  {
    "query": "string",
    "image_path": "path/to/image.png",
    "reference_answer": "string",
    "grounding_labels": ["path/to/relevant_image.png"]
  }
]
```

```python
from mmrag_eval import load_from_json
samples = load_from_json("dataset.json")
```

Also loadable from HuggingFace datasets:

```python
from mmrag_eval import load_from_hf
samples = load_from_hf("ritaban-b/mmrag-eval", split="train")
```

Without `split`, it uses the `test` split if there is one, otherwise the only split.

The dataset needs the same fields as columns. Instead of `image_path` it can have an `image` column with embedded images, as ours does. Those images are saved as files in the HuggingFace datasets cache, and `image_path` and `grounding_labels` both hold the paths of those files. For a retrieval corpus, index `[s.image_path for s in samples]`.

---

## Custom Grounding Function (GPT-4V)

```python
import openai, base64

def gpt4v_grounding(image_path: str, text: str) -> float:
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    response = openai.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                {"type": "text", "text": f"On a scale of 0–1, how well does this text describe only what is visible in the image? Text: '{text}'. Reply with a single float."},
            ],
        }],
        max_tokens=10,
    )
    return float(response.choices[0].message.content.strip())

results = evaluate(samples, retrieved_images, generated_answers, grounding_fn=gpt4v_grounding)
```

---

## Reproducing Baseline Results

The results in Table 1 and Table 2 of the paper are produced by three scripts that must be run in order. No API keys are required — the baseline scripts run entirely locally. (The dataset construction pipeline does require API keys, but that is separate; see `scripts/dataset_construction/README.md`.)

The scripts are in this repo, not in the PyPI package. Clone it and install it with the `baseline` extra:

```bash
git clone https://github.com/ritabanb/mmrag-eval.git
cd mmrag-eval
pip install -e ".[baseline]"
```

The scripts read the dataset from `data/combined/` (about 30 MB), which is not in the repo. The first script you run downloads it from HuggingFace, pinned to version `v0.2.1` so that later dataset releases don't change the results. To download it separately, run `python scripts/fetch_data.py`.

Each script overwrites its file in `results/`; run `git checkout results/` to get the published files back.

**Step 1 — CLIP retrieval**

```bash
python scripts/baseline_clip.py
```

Downloads `openai/clip-vit-base-patch32` on first run (~600 MB), embeds all 198 images, and writes `results/clip_image_embeddings.pt` (cached on subsequent runs) and `results/clip_retrieved.json`. Allow 1–2 minutes on CPU for the initial embedding pass; subsequent runs skip re-embedding and finish in seconds.

**Step 2 — BM25 retrieval**

```bash
python scripts/baseline_bm25.py
```

Builds a BM25 index over the `reference_answer` field of all 198 records and writes `results/bm25_retrieved.json`. Completes in under a second.

**Step 3 — Score and aggregate**

```bash
python scripts/run_baseline_eval.py
```

Reads both retrieved files, scores with `retrieval_quality` at k=5, prints per-category and overall results, and writes `results/baseline_results.json` — the source of the numbers reported in the paper. A few of the 198 images look identical to CLIP, so their order can differ between library versions and move CLIP's nDCG@5 by about 0.002.

---

## Contributing

Contributions are welcome — especially new metrics, dataset loaders, and evaluation integrations.

1. Fork the repo and create a feature branch.
2. Add tests for any new metric in `tests/test_metrics.py`.
3. Run `pytest` and make sure all tests pass.
4. Open a pull request with a clear description of what you added and why.

Please open an issue first for significant changes so we can discuss the approach.

---

## Citation

If you use mmrag-eval in your research, please cite:

```bibtex
@software{mmrag_eval,
  author  = {Bhattacharya, Ritaban},
  title   = {{mmrag-eval}: Benchmark for Evaluating Grounding Quality in Multimodal RAG Systems},
  year    = {2026},
  url     = {https://github.com/ritabanb/mmrag-eval},
  note    = {Dataset: https://huggingface.co/datasets/ritaban-b/mmrag-eval},
}
```

---

## License

MIT — see [LICENSE](LICENSE).

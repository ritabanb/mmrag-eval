from __future__ import annotations

import math
from typing import Callable, Optional

_clip_cache: dict[str, tuple] = {}


def _load_clip(model_name: str):
    if model_name not in _clip_cache:
        from transformers import CLIPModel, CLIPProcessor

        model = CLIPModel.from_pretrained(model_name)
        processor = CLIPProcessor.from_pretrained(model_name)
        model.eval()
        _clip_cache[model_name] = (model, processor)
    return _clip_cache[model_name]


def open_rgb(image_path: str):
    """Open an image so that CLIP sees the same pixels on every transformers version."""
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    # Pillow can leave a palette image's transparent color in info after the conversion.
    # transformers 5 would paint every pixel of that color white, and transformers 4 would
    # not, so the same image would score differently.
    image.info.pop("transparency", None)
    return image


def _projected(output):
    """
    CLIP features as a tensor. transformers 4 returns the tensor itself; transformers 5
    returns an output object whose pooler_output is already projected.
    """
    import torch

    return output if isinstance(output, torch.Tensor) else output.pooler_output


def _split_into_chunks(tokenizer, text: str, max_length: int) -> list[list[int]]:
    """
    Token ids of text as sequences of at most max_length, each with CLIP's start and end tokens.

    Text that fits comes back as one unchanged sequence. Longer text is split into chunks of
    similar size, between words where possible, without dropping any tokens. Similar sizes
    matter because the chunk scores are averaged: a leftover chunk of one or two tokens would
    count as much as a full one.
    """
    # verbose=False: no "sequence is too long" warning, since that case is handled here.
    encoded = tokenizer(text, return_offsets_mapping=True, verbose=False)
    ids = encoded["input_ids"]
    if len(ids) <= max_length:
        return [ids]

    start_token, *body, end_token = ids
    offsets = encoded["offset_mapping"][1:-1]
    limit = max_length - 2

    chunks = []
    start = 0
    while start < len(body):
        remaining = len(body) - start
        size = math.ceil(remaining / math.ceil(remaining / limit))
        end = start + size
        if end < len(body):
            # Move back to the nearest word start, but not so far that the chunk gets tiny.
            for i in range(end, start + size // 2, -1):
                if text[offsets[i][0] - 1].isspace():
                    end = i
                    break
        chunks.append([start_token, *body[start:end], end_token])
        start = end
    return chunks


def clip_similarity(
    image_path: str,
    text: str,
    model_name: str = "openai/clip-vit-base-patch32",
) -> float:
    """
    Cosine similarity between CLIP image and text embeddings, in [0, 1].
    Computed from the normalized feature vectors directly — not from logits_per_image,
    which are scaled by ~100 and would saturate any sigmoid.
    Result is shifted from [-1, 1] to [0, 1] via (sim + 1) / 2.

    CLIP reads a limited number of tokens at once (77 for the default model, including the
    start and end tokens). Longer text is split into chunks of similar size, and the result
    is the mean of the chunk scores, so the whole text counts.
    """
    import torch

    model, processor = _load_clip(model_name)
    pixel_values = processor(images=open_rgb(image_path), return_tensors="pt")["pixel_values"]
    chunks = _split_into_chunks(
        processor.tokenizer, text, model.config.text_config.max_position_embeddings
    )
    with torch.no_grad():
        image_features = _projected(model.get_image_features(pixel_values=pixel_values))
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        sims = []
        for chunk in chunks:
            input_ids = torch.tensor([chunk])
            text_features = _projected(
                model.get_text_features(
                    input_ids=input_ids, attention_mask=torch.ones_like(input_ids)
                )
            )
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            sims.append((image_features @ text_features.T).item())
    return (sum(sims) / len(sims) + 1) / 2


def score(
    image_path: str,
    answer: str,
    reference_answer: Optional[str] = None,
    grounding_fn: Optional[Callable[[str, str], float]] = None,
    model_name: str = "openai/clip-vit-base-patch32",
) -> dict:
    """
    Score how well an answer is grounded in an image.

    grounding_fn: optional override (e.g. GPT-4V) with signature (image_path, text) -> float.
    When provided, CLIP is not called.
    """
    method = "custom" if grounding_fn else "clip"
    _score = grounding_fn if grounding_fn else lambda p, t: clip_similarity(p, t, model_name)

    result: dict = {
        "grounding_fidelity": _score(image_path, answer),
        "method": method,
    }

    if reference_answer is not None:
        ref = _score(image_path, reference_answer)
        result["reference_fidelity"] = ref
        result["relative_fidelity"] = result["grounding_fidelity"] / ref if ref > 0 else 0.0

    return result

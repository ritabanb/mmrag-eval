"""CLIP scoring run through the real transformers code, using a tiny random model."""
from __future__ import annotations

import logging

import pytest
from PIL import Image

from mmrag_eval import MMRagSample, evaluate
from mmrag_eval.metrics.grounding_fidelity import _split_into_chunks, clip_similarity

# In the tiny tokenizer one character is one token, and CLIP adds a start and an end token.
MAX_CHARS = 75


@pytest.fixture
def image_path(tmp_path) -> str:
    path = tmp_path / "image.png"
    Image.linear_gradient("L").convert("RGB").save(path)
    return str(path)


def _reference_score(model_dir: str, image_path: str, text: str) -> float:
    """The score computed from CLIP's sub-modules, whose outputs are the same on 4.x and 5.x."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(model_dir).eval()
    processor = CLIPProcessor.from_pretrained(model_dir)
    inputs = processor(
        text=[text], images=Image.open(image_path).convert("RGB"), return_tensors="pt"
    )
    with torch.no_grad():
        vision = model.vision_model(pixel_values=inputs["pixel_values"]).pooler_output
        words = model.text_model(input_ids=inputs["input_ids"]).pooler_output
        cosine = torch.nn.functional.cosine_similarity(
            model.visual_projection(vision), model.text_projection(words)
        ).item()
    return (cosine + 1) / 2


class TestShortText:
    @pytest.mark.parametrize("text", ["", "a red chart", "a" * MAX_CHARS])
    def test_is_the_shifted_cosine_of_the_projected_features(self, tiny_clip, image_path, text):
        expected = _reference_score(tiny_clip, image_path, text)
        assert clip_similarity(image_path, text, tiny_clip) == pytest.approx(expected, abs=1e-6)


def test_palette_transparency_does_not_change_the_score(tiny_clip, tmp_path):
    # Pillow keeps the transparent color in image.info after convert("RGB"). transformers 5
    # would then paint every pixel of that color white; transformers 4 ignores it.
    image = Image.linear_gradient("L").quantize(4)
    image.save(tmp_path / "transparent.png", transparency=0)
    image.save(tmp_path / "opaque.png")

    transparent = clip_similarity(str(tmp_path / "transparent.png"), "a chart", tiny_clip)
    opaque = clip_similarity(str(tmp_path / "opaque.png"), "a chart", tiny_clip)
    assert transparent == pytest.approx(opaque, abs=1e-6)


class TestLongText:
    def test_is_the_mean_of_even_word_aligned_chunks(self, tiny_clip, image_path):
        # 25 four-token words = 100 tokens. That needs two chunks: 50 tokens each, moved back
        # to a word boundary, gives 12 words and 13 words.
        expected = (
            clip_similarity(image_path, "word " * 12, tiny_clip)
            + clip_similarity(image_path, "word " * 13, tiny_clip)
        ) / 2
        score = clip_similarity(image_path, "word " * 25, tiny_clip)
        assert score == pytest.approx(expected, abs=1e-6)

    def test_end_of_the_text_affects_the_score(self, tiny_clip, image_path):
        opening = "the chart compares five models " * 6
        a = clip_similarity(image_path, opening + "by accuracy", tiny_clip)
        b = clip_similarity(image_path, opening + "zzz qqq 999", tiny_clip)
        assert abs(a - b) > 1e-6

    @pytest.mark.parametrize(
        "text",
        [
            "a" * (MAX_CHARS + 1),  # no spaces, so the split has to fall inside the word
            "word " * 19,  # one token over the limit
            "a " + "b" * 200 + " c",
            "Encoder\u2013decoder (CNN)\n shows 4 stages. " * 9,
        ],
    )
    def test_split_keeps_every_token_and_leaves_no_tiny_chunk(self, tiny_clip, text):
        from transformers import CLIPProcessor

        tokenizer = CLIPProcessor.from_pretrained(tiny_clip).tokenizer
        start, *body, end = tokenizer(text, verbose=False)["input_ids"]

        chunks = _split_into_chunks(tokenizer, text, max_length=77)

        assert len(chunks) > 1
        assert [token for chunk in chunks for token in chunk[1:-1]] == body
        assert all(chunk[0] == start and chunk[-1] == end for chunk in chunks)
        assert max(map(len, chunks)) <= 77
        assert min(map(len, chunks)) >= 77 // 4

    def test_does_not_warn_about_sequence_length(self, tiny_clip, image_path, caplog):
        logger = logging.getLogger("transformers")
        logger.addHandler(caplog.handler)
        try:
            clip_similarity(image_path, "word " * 40, tiny_clip)
        finally:
            logger.removeHandler(caplog.handler)
        assert "sequence length" not in caplog.text


def test_evaluate_scores_long_reference_answers_with_clip(tiny_clip, image_path):
    sample = MMRagSample(
        query="What is shown?",
        image_path=image_path,
        reference_answer="A gradient from black at the top to white at the bottom. " * 5,
        grounding_labels=[image_path],
    )
    results = evaluate([sample], [[image_path]], ["A gradient."], clip_model=tiny_clip)

    scores = results["per_sample"][0]
    assert scores["method"] == "clip"
    assert 0.0 <= scores["grounding_fidelity"] <= 1.0
    assert 0.0 <= scores["reference_fidelity"] <= 1.0
    assert scores["relative_fidelity"] == pytest.approx(
        scores["grounding_fidelity"] / scores["reference_fidelity"]
    )

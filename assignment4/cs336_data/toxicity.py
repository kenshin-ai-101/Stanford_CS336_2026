from __future__ import annotations

from functools import lru_cache

import fasttext

from cs336_data.langid import _sanitize_single_line, resolve_classifier_path


@lru_cache(maxsize=1)
def _load_nsfw_model() -> fasttext.FastText._FastText:
    model_path = resolve_classifier_path("dolma_fasttext_nsfw_jigsaw_model.bin")
    return fasttext.load_model(str(model_path))


@lru_cache(maxsize=1)
def _load_hatespeech_model() -> fasttext.FastText._FastText:
    model_path = resolve_classifier_path("dolma_fasttext_hatespeech_jigsaw_model.bin")
    return fasttext.load_model(str(model_path))


def classify_nsfw(text: str) -> tuple[str, float]:
    """Classify text as 'nsfw' or 'non-nsfw' using the Dolma Jigsaw fastText model."""
    model = _load_nsfw_model()
    cleaned = _sanitize_single_line(text)
    if not cleaned:
        return ("non-nsfw", 1.0)
    labels, scores = model.predict(cleaned, k=1)
    label = labels[0].removeprefix("__label__")
    score = float(scores[0])
    return (label, score)


def classify_toxic_speech(text: str) -> tuple[str, float]:
    """Classify text as 'toxic' or 'non-toxic' using the Dolma Jigsaw fastText model."""
    model = _load_hatespeech_model()
    cleaned = _sanitize_single_line(text)
    if not cleaned:
        return ("non-toxic", 1.0)
    labels, scores = model.predict(cleaned, k=1)
    label = labels[0].removeprefix("__label__")
    score = float(scores[0])
    return (label, score)

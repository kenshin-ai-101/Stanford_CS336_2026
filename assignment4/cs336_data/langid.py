from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import fasttext

from cs336_data.common import get_shared_assets_path

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent


def resolve_classifier_path(filename: str) -> Path:
    """Locate a fastText classifier model in shared or local-shared-data directories."""
    candidates = [
        get_shared_assets_path() / "classifiers" / filename,
        _PACKAGE_ROOT / "local-shared-data" / "classifiers" / filename,
    ]
    for path in candidates:
        if path.is_file():
            return path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Classifier model {filename!r} not found. Searched: {searched}. "
        "Run `uv run scripts/download_data.py --offline-only` to download classifier weights."
    )


@lru_cache(maxsize=1)
def _load_lid_model() -> fasttext.FastText._FastText:
    model_path = resolve_classifier_path("lid.176.bin")
    return fasttext.load_model(str(model_path))


def _sanitize_single_line(text: str) -> str:
    return " ".join(text.splitlines()).strip()


def identify_language(text: str) -> tuple[str, float]:
    """Identify the primary language of text using fastText lid.176.bin."""
    model = _load_lid_model()
    cleaned = _sanitize_single_line(text)
    if not cleaned:
        return ("unknown", 0.0)
    labels, scores = model.predict(cleaned, k=1)
    lang = labels[0].removeprefix("__label__")
    score = float(scores[0])
    return (lang, score)


def is_english(text: str, threshold: float = 0.7) -> bool:
    """Return True if text is identified as English with probability >= threshold."""
    lang, score = identify_language(text)
    return lang == "en" and score >= threshold

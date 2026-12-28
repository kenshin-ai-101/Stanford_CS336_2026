from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path

import fasttext

from cs336_data.common import get_shared_assets_path
from cs336_data.langid import _sanitize_single_line

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_WORD_RE = re.compile(r"\w+")
_ALPHA_RE = re.compile(r"[A-Za-z]")

_BOILERPLATE_PATTERNS = (
    re.compile(r"\bcopyright\b|©", re.IGNORECASE),
    re.compile(r"\ball rights reserved\b", re.IGNORECASE),
    re.compile(r"\bpowered by\b", re.IGNORECASE),
    re.compile(r"\b(?:log\s*in|sign\s*in|register|memberlist|usergroups)\b", re.IGNORECASE),
    re.compile(r"\b(?:faq|forum index|discussion forums|private messages)\b", re.IGNORECASE),
    re.compile(r"\b(?:privacy policy|terms of (?:use|service)|cookie policy|subscribe now)\b", re.IGNORECASE),
)

_PROSE_CUES = (
    re.compile(r"\(\s*[A-Z][a-z]+\s+\d{4}"),  # academic/encyclopedia citations e.g. (Bakunin 1873)
    re.compile(r"^\d+(?:\.\d+)*\s+[A-Z]", re.MULTILINE),  # numbered section headings
    re.compile(r"[.;:]\s+[A-Z]"),  # multi-sentence prose
)


def gopher_quality_filter(text: str) -> bool:
    """Apply the Gopher (Rae et al., 2021) heuristic quality filters."""
    words = _WORD_RE.findall(text)
    num_words = len(words)
    if num_words < 50 or num_words > 100_000:
        return False

    mean_word_len = sum(len(w) for w in words) / num_words
    if mean_word_len < 3.0 or mean_word_len > 10.0:
        return False

    lines = text.splitlines()
    if lines:
        ellipsis_lines = sum(1 for line in lines if line.rstrip().endswith("..."))
        if (ellipsis_lines / len(lines)) > 0.30:
            return False

    alpha_words = sum(1 for w in words if _ALPHA_RE.search(w))
    return not alpha_words / num_words < 0.8


def _find_quality_model_path() -> Path | None:
    candidates = [
        get_shared_assets_path() / "classifiers" / "quality_classifier.bin",
        _PACKAGE_ROOT / "local-shared-data" / "classifiers" / "quality_classifier.bin",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


@lru_cache(maxsize=1)
def _load_quality_model() -> fasttext.FastText._FastText | None:
    path = _find_quality_model_path()
    if path is None:
        return None
    return fasttext.load_model(str(path))


def train_quality_classifier(
    training_file: Path,
    output_model_path: Path,
    *,
    epoch: int = 10,
    lr: float = 0.5,
    word_ngrams: int = 2,
    dim: int = 64,
) -> Path:
    """Train a fastText binary quality classifier (__label__wiki vs __label__cc)."""
    model = fasttext.train_supervised(
        input=str(training_file),
        epoch=epoch,
        lr=lr,
        wordNgrams=word_ngrams,
        dim=dim,
    )
    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(output_model_path))
    _load_quality_model.cache_clear()
    return output_model_path


def _heuristic_quality_score(text: str) -> tuple[str, float]:
    """Calibrated logistic scorer distinguishing Wikipedia/reference prose ('wiki') from web boilerplate ('cc')."""
    words = _WORD_RE.findall(text)
    num_words = len(words)
    if num_words == 0:
        return ("cc", 0.99)

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    num_lines = max(len(lines), 1)
    avg_words_per_line = num_words / num_lines
    mean_word_len = sum(len(w) for w in words) / num_words
    alpha_ratio = sum(1 for w in words if _ALPHA_RE.search(w)) / num_words

    # Sentence / prose density
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip().split()) >= 4]
    sentence_ratio = len(sentences) / max(num_lines, 1)

    # Boilerplate hit count
    boilerplate_hits = sum(1 for pat in _BOILERPLATE_PATTERNS if pat.search(text))
    prose_hits = sum(1 for pat in _PROSE_CUES if pat.search(text))

    # Exclamation / shouting density
    excl_density = text.count("!") / max(num_words, 1)

    # Linear log-odds for 'wiki'
    logit = -1.5
    if gopher_quality_filter(text):
        logit += 1.5
    else:
        logit -= 1.5

    if num_words >= 200:
        logit += 1.2
    elif num_words < 120:
        logit -= 1.0

    if avg_words_per_line >= 20.0:
        logit += 1.5
    elif avg_words_per_line < 12.0:
        logit -= 1.2

    if 4.2 <= mean_word_len <= 7.0:
        logit += 0.6

    if alpha_ratio >= 0.90:
        logit += 0.4
    elif alpha_ratio < 0.80:
        logit -= 1.0

    if sentence_ratio >= 1.5:
        logit += 0.8

    logit += 0.7 * prose_hits
    logit -= 1.2 * boilerplate_hits
    if excl_density > 0.015:
        logit -= 1.5

    prob_wiki = 1.0 / (1.0 + math.exp(-max(min(logit, 20.0), -20.0)))
    if prob_wiki >= 0.5:
        return ("wiki", float(prob_wiki))
    return ("cc", float(1.0 - prob_wiki))


def classify_quality(text: str) -> tuple[str, float]:
    """Classify document quality as 'wiki' (high quality) or 'cc' (low quality) with confidence score."""
    model = _load_quality_model()
    if model is not None:
        cleaned = _sanitize_single_line(text)
        if not cleaned:
            return ("cc", 1.0)
        labels, scores = model.predict(cleaned, k=1)
        return (labels[0].removeprefix("__label__"), float(scores[0]))
    return _heuristic_quality_score(text)

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import mmh3
from xopen import xopen

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")


def exact_line_deduplication(
    input_files: list[os.PathLike],
    output_directory: os.PathLike,
) -> None:
    """Remove any line that appears more than once across the entire corpus of input_files."""
    out_dir = Path(output_directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    line_counts: Counter[bytes] = Counter()
    for filepath in input_files:
        with xopen(filepath, "r", encoding="utf-8") as f:
            for line in f:
                digest = hashlib.blake2b(line.encode("utf-8"), digest_size=16).digest()
                line_counts[digest] += 1

    for filepath in input_files:
        src = Path(filepath)
        dst = out_dir / src.name
        with xopen(src, "r", encoding="utf-8") as fin, xopen(dst, "w", encoding="utf-8") as fout:
            for line in fin:
                digest = hashlib.blake2b(line.encode("utf-8"), digest_size=16).digest()
                if line_counts[digest] == 1:
                    fout.write(line)


def _normalize_text(text: str) -> str:
    """Normalize text for MinHash deduplication: NFD accent strip, lowercase, drop punctuation, collapse spaces."""
    nfd = unicodedata.normalize("NFD", text)
    no_accents = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    lowered = no_accents.lower()
    no_punct = _PUNCT_RE.sub(" ", lowered)
    return _WS_RE.sub(" ", no_punct).strip()


def _extract_word_ngrams(normalized_text: str, n: int) -> set[str]:
    words = normalized_text.split()
    if not words:
        return {""}
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _compute_minhash_signature(ngram_set: set[str], num_hashes: int) -> list[int]:
    signature = [0xFFFFFFFF] * num_hashes
    for gram in ngram_set:
        gram_bytes = gram.encode("utf-8")
        for seed in range(num_hashes):
            h = mmh3.hash(gram_bytes, seed=seed, signed=False)
            signature[seed] = min(signature[seed], h)
    return signature


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def minhash_deduplication(
    input_files: list[os.PathLike],
    num_hashes: int,
    num_bands: int,
    ngrams: int,
    jaccard_threshold: float,
    output_directory: os.PathLike,
) -> None:
    """Fuzzy document deduplication using MinHash + LSH banding + exact Jaccard verification."""
    if num_hashes % num_bands != 0:
        raise ValueError(f"num_hashes ({num_hashes}) must be divisible by num_bands ({num_bands})")

    out_dir = Path(output_directory)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = [Path(p) for p in input_files]
    n_docs = len(paths)
    if n_docs == 0:
        return

    raw_texts: list[str] = []
    doc_ngrams: list[set[str]] = []
    signatures: list[list[int]] = []

    for path in paths:
        with xopen(path, "r", encoding="utf-8") as f:
            raw = f.read()
        raw_texts.append(raw)
        norm = _normalize_text(raw)
        grams = _extract_word_ngrams(norm, ngrams)
        doc_ngrams.append(grams)
        signatures.append(_compute_minhash_signature(grams, num_hashes))

    rows_per_band = num_hashes // num_bands
    candidate_pairs: set[tuple[int, int]] = set()

    for band in range(num_bands):
        start = band * rows_per_band
        end = start + rows_per_band
        buckets: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for doc_idx, sig in enumerate(signatures):
            band_key = tuple(sig[start:end])
            buckets[band_key].append(doc_idx)
        for doc_indices in buckets.values():
            if len(doc_indices) > 1:
                for i in range(len(doc_indices)):
                    for j in range(i + 1, len(doc_indices)):
                        a, b = doc_indices[i], doc_indices[j]
                        candidate_pairs.add((a, b) if a < b else (b, a))

    uf = _UnionFind(n_docs)
    for a, b in candidate_pairs:
        grams_a, grams_b = doc_ngrams[a], doc_ngrams[b]
        union_size = len(grams_a | grams_b)
        if union_size == 0:
            jaccard = 1.0
        else:
            jaccard = len(grams_a & grams_b) / union_size
        if jaccard >= jaccard_threshold:
            uf.union(a, b)

    kept_roots: set[int] = set()
    for doc_idx, path in enumerate(paths):
        root = uf.find(doc_idx)
        if root in kept_roots:
            continue
        kept_roots.add(root)
        dst = out_dir / path.name
        with xopen(dst, "w", encoding="utf-8") as fout:
            fout.write(raw_texts[doc_idx])

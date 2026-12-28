from __future__ import annotations

import functools
import heapq
import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator

import regex

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PAT_RE = regex.compile(PAT)
BYTE_TO_BYTES = [bytes([i]) for i in range(256)]


class _HeapItem:
    __slots__ = ("count", "pair")

    def __init__(self, count: int, pair: tuple[bytes, bytes]) -> None:
        self.count = count
        self.pair = pair

    def __lt__(self, other: _HeapItem) -> bool:
        if self.count != other.count:
            return self.count > other.count
        return self.pair > other.pair


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    vocab: dict[int, bytes] = {i: BYTE_TO_BYTES[i] for i in range(256)}
    existing_values = set(vocab.values())
    next_id = 256
    for st in special_tokens:
        st_bytes = st.encode("utf-8")
        if st_bytes not in existing_values:
            vocab[next_id] = st_bytes
            existing_values.add(st_bytes)
            next_id += 1

    with open(input_path, encoding="utf-8") as f:
        text = f.read()

    if special_tokens:
        sorted_special = sorted(special_tokens, key=len, reverse=True)
        split_pat = regex.compile("|".join(regex.escape(t) for t in sorted_special))
        chunks = split_pat.split(text)
    else:
        chunks = [text]

    word_counts: Counter[bytes] = Counter()
    for chunk in chunks:
        if not chunk:
            continue
        for match in PAT_RE.finditer(chunk):
            word_counts[match.group(0).encode("utf-8")] += 1

    words: list[list[bytes]] = []
    freqs: list[int] = []
    pair_counts: dict[tuple[bytes, bytes], int] = defaultdict(int)
    pair_to_words: dict[tuple[bytes, bytes], set[int]] = defaultdict(set)

    for w_bytes, freq in word_counts.items():
        if len(w_bytes) < 2:
            continue
        wid = len(words)
        w = [BYTE_TO_BYTES[b] for b in w_bytes]
        words.append(w)
        freqs.append(freq)
        for j in range(len(w) - 1):
            p = (w[j], w[j + 1])
            pair_counts[p] += freq
            pair_to_words[p].add(wid)

    heap: list[_HeapItem] = [_HeapItem(c, p) for p, c in pair_counts.items() if c > 0]
    heapq.heapify(heap)

    merges: list[tuple[bytes, bytes]] = []
    num_merges = vocab_size - len(vocab)

    for _ in range(max(0, num_merges)):
        best_pair: tuple[bytes, bytes] | None = None
        while heap:
            item = heapq.heappop(heap)
            if item.count > 0 and pair_counts.get(item.pair, 0) == item.count:
                best_pair = item.pair
                break
        if best_pair is None:
            break

        a, b = best_pair
        merged = a + b
        merges.append(best_pair)
        vocab[next_id] = merged
        next_id += 1

        affected = list(pair_to_words.pop(best_pair, ()))
        changed_pairs: set[tuple[bytes, bytes]] = set()

        for wid in affected:
            word = words[wid]
            freq = freqs[wid]
            n = len(word)
            new_word: list[bytes] = []
            i = 0
            merged_any = False
            while i < n:
                if i + 1 < n and word[i] == a and word[i + 1] == b:
                    new_word.append(merged)
                    i += 2
                    merged_any = True
                else:
                    new_word.append(word[i])
                    i += 1
            if not merged_any:
                continue

            old_pairs_set: set[tuple[bytes, bytes]] = set()
            for j in range(n - 1):
                p = (word[j], word[j + 1])
                pair_counts[p] -= freq
                changed_pairs.add(p)
                old_pairs_set.add(p)

            new_pairs_set: set[tuple[bytes, bytes]] = set()
            m = len(new_word)
            for j in range(m - 1):
                p = (new_word[j], new_word[j + 1])
                pair_counts[p] += freq
                changed_pairs.add(p)
                new_pairs_set.add(p)

            for p in old_pairs_set - new_pairs_set:
                if p != best_pair:
                    pair_to_words[p].discard(wid)
            for p in new_pairs_set - old_pairs_set:
                pair_to_words[p].add(wid)

            words[wid] = new_word

        pair_counts.pop(best_pair, None)
        for p in changed_pairs:
            c = pair_counts.get(p, 0)
            if c > 0:
                heapq.heappush(heap, _HeapItem(c, p))
            else:
                pair_counts.pop(p, None)

    return vocab, merges


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.vocab: dict[int, bytes] = dict(vocab)
        self.merges: list[tuple[bytes, bytes]] = list(merges)
        self.special_tokens: list[str] = list(special_tokens) if special_tokens else []

        self.bytes_to_id: dict[bytes, int] = {v: k for k, v in self.vocab.items()}
        for st in self.special_tokens:
            st_bytes = st.encode("utf-8")
            if st_bytes not in self.bytes_to_id:
                new_id = len(self.vocab)
                self.vocab[new_id] = st_bytes
                self.bytes_to_id[st_bytes] = new_id

        self.merge_ranks: dict[tuple[bytes, bytes], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }

        if self.special_tokens:
            sorted_special = sorted(self.special_tokens, key=len, reverse=True)
            self._special_re = regex.compile(
                "(" + "|".join(regex.escape(t) for t in sorted_special) + ")"
            )
            self._special_set = set(self.special_tokens)
        else:
            self._special_re = None
            self._special_set = set()

        self._encode_word_cached = functools.lru_cache(maxsize=4096)(self._encode_word)

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | os.PathLike,
        merges_filepath: str | os.PathLike,
        special_tokens: list[str] | None = None,
    ) -> Tokenizer:
        with open(vocab_filepath, encoding="utf-8") as vf:
            raw_vocab = json.load(vf)
        vocab = {int(k): v.encode("latin-1") if isinstance(v, str) else bytes(v) for k, v in raw_vocab.items()}
        merges: list[tuple[bytes, bytes]] = []
        with open(merges_filepath, encoding="utf-8") as mf:
            for line in mf:
                parts = line.rstrip("\n").split(" ")
                if len(parts) == 2:
                    merges.append((parts[0].encode("latin-1"), parts[1].encode("latin-1")))
        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)

    def _encode_word(self, word_bytes: bytes) -> tuple[int, ...]:
        if len(word_bytes) == 1:
            return (self.bytes_to_id[word_bytes],)
        tokens = [BYTE_TO_BYTES[b] for b in word_bytes]
        merge_ranks = self.merge_ranks
        while len(tokens) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                rank = merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged = a + b
            new_tokens: list[bytes] = []
            i = 0
            n = len(tokens)
            while i < n:
                if i + 1 < n and tokens[i] == a and tokens[i + 1] == b:
                    new_tokens.append(merged)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1
            tokens = new_tokens
        bytes_to_id = self.bytes_to_id
        return tuple(bytes_to_id[t] for t in tokens)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        if self._special_re is not None:
            parts = self._special_re.split(text)
        else:
            parts = [text]

        for part in parts:
            if not part:
                continue
            if part in self._special_set:
                ids.append(self.bytes_to_id[part.encode("utf-8")])
            else:
                for match in PAT_RE.finditer(part):
                    ids.extend(self._encode_word_cached(match.group(0).encode("utf-8")))
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for chunk in iterable:
            yield from self.encode(chunk)

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

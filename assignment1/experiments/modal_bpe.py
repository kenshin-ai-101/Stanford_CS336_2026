"""
Modal CPU runner for Assignment 1 BPE training, profiling, tokenizer experiments,
and uint16 dataset tokenization (TinyStories + OpenWebText).
"""
from __future__ import annotations

import gzip
import heapq
import json
import os
import resource
import shutil
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import modal


app = modal.App("cs336-a1-bpe")

vol = modal.Volume.from_name("cs336-a1-data", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "regex", "torch", "einops", "jaxtyping")
    .add_local_dir("cs336_basics", remote_path="/root/cs336_basics")
)

with image.imports():
    import numpy as np
    import regex

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
BYTE_TO_BYTES = [bytes([i]) for i in range(256)]


def find_chunk_boundaries(file_path: str, desired_num_chunks: int, split_special_token: bytes, max_bytes: int | None = None) -> list[int]:
    file_size = os.path.getsize(file_path)
    if max_bytes is not None:
        file_size = min(file_size, max_bytes)
    chunk_size = max(1, file_size // desired_num_chunks)
    boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    boundaries[-1] = file_size

    mini_chunk_size = 4096
    with open(file_path, "rb") as f:
        for bi in range(1, len(boundaries) - 1):
            pos = boundaries[bi]
            f.seek(pos)
            while True:
                mini = f.read(mini_chunk_size)
                if mini == b"":
                    boundaries[bi] = file_size
                    break
                found = mini.find(split_special_token)
                if found != -1:
                    boundaries[bi] = min(pos + found, file_size)
                    break
                pos += mini_chunk_size
                if pos >= file_size:
                    boundaries[bi] = file_size
                    break
    return sorted(set(boundaries))


def _pretokenize_chunk(args: tuple[str, int, int, list[str]]) -> Counter[bytes]:
    file_path, start, end, special_tokens = args
    pat_re = regex.compile(PAT)
    with open(file_path, "rb") as f:
        f.seek(start)
        raw = f.read(end - start)
    text = raw.decode("utf-8", errors="ignore")
    if special_tokens:
        sorted_special = sorted(special_tokens, key=len, reverse=True)
        split_pat = regex.compile("|".join(regex.escape(t) for t in sorted_special))
        chunks = split_pat.split(text)
    else:
        chunks = [text]
    counts: Counter[bytes] = Counter()
    for ch in chunks:
        if not ch:
            continue
        for m in pat_re.finditer(ch):
            counts[m.group(0).encode("utf-8")] += 1
    return counts


class _HeapItem:
    __slots__ = ("count", "pair")
    def __init__(self, count: int, pair: tuple[bytes, bytes]) -> None:
        self.count = count
        self.pair = pair
    def __lt__(self, other: "_HeapItem") -> bool:
        if self.count != other.count:
            return self.count > other.count
        return self.pair > other.pair


def train_bpe_parallel(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
    num_workers: int = 16,
    max_bytes: int | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]], dict]:
    t0 = time.perf_counter()

    vocab: dict[int, bytes] = {i: BYTE_TO_BYTES[i] for i in range(256)}
    existing_values = set(vocab.values())
    next_id = 256
    for st in special_tokens:
        st_bytes = st.encode("utf-8")
        if st_bytes not in existing_values:
            vocab[next_id] = st_bytes
            existing_values.add(st_bytes)
            next_id += 1

    split_tok = special_tokens[0].encode("utf-8") if special_tokens else b"\n"
    boundaries = find_chunk_boundaries(input_path, num_workers * 4, split_tok, max_bytes=max_bytes)
    tasks = [(input_path, boundaries[i], boundaries[i + 1], special_tokens) for i in range(len(boundaries) - 1)]
    bytes_processed = boundaries[-1]

    t_pre0 = time.perf_counter()
    word_counts: Counter[bytes] = Counter()
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        for c in ex.map(_pretokenize_chunk, tasks):
            word_counts.update(c)
    t_pre1 = time.perf_counter()

    t_init0 = time.perf_counter()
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
    t_init1 = time.perf_counter()

    t_merge0 = time.perf_counter()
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

    t_merge1 = time.perf_counter()
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    longest_id, longest_bytes = max(vocab.items(), key=lambda kv: len(kv[1]))
    stats = {
        "bytes_processed": bytes_processed,
        "unique_pretokens": len(word_counts),
        "vocab_size": len(vocab),
        "num_merges": len(merges),
        "pretokenize_sec": round(t_pre1 - t_pre0, 3),
        "pair_init_sec": round(t_init1 - t_init0, 3),
        "merge_sec": round(t_merge1 - t_merge0, 3),
        "total_sec": round(t_merge1 - t0, 3),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "longest_token_id": longest_id,
        "longest_token_len_bytes": len(longest_bytes),
        "longest_token_repr": repr(longest_bytes.decode("utf-8", errors="replace")),
        "longest_token_hex": longest_bytes.hex(),
    }
    return vocab, merges, stats


def save_tokenizer(vocab: dict[int, bytes], merges: list[tuple[bytes, bytes]], prefix: str) -> None:
    vocab_ser = {str(k): v.hex() for k, v in vocab.items()}
    merges_ser = [[a.hex(), b.hex()] for a, b in merges]
    with open(f"{prefix}_vocab.json", "w") as f:
        json.dump(vocab_ser, f)
    with open(f"{prefix}_merges.json", "w") as f:
        json.dump(merges_ser, f)


def load_tokenizer(prefix: str):
    import sys
    sys.path.insert(0, "/root")
    from cs336_basics.bpe import Tokenizer

    with open(f"{prefix}_vocab.json") as f:
        vocab = {int(k): bytes.fromhex(v) for k, v in json.load(f).items()}
    with open(f"{prefix}_merges.json") as f:
        merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in json.load(f)]
    return Tokenizer(vocab=vocab, merges=merges, special_tokens=["<|endoftext|>"])


def _encode_chunk_worker(args: tuple[str, int, int, str]) -> 'np.ndarray':
    file_path, start, end, tok_prefix = args
    tok = load_tokenizer(tok_prefix)
    with open(file_path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8", errors="ignore")
    ids = tok.encode(text)
    return np.array(ids, dtype=np.uint16)


def encode_file_parallel(file_path: str, tok_prefix: str, out_npy: str, num_workers: int = 16, max_bytes: int | None = None) -> dict:
    t0 = time.perf_counter()
    boundaries = find_chunk_boundaries(file_path, num_workers * 4, b"<|endoftext|>", max_bytes=max_bytes)
    tasks = [(file_path, boundaries[i], boundaries[i + 1], tok_prefix) for i in range(len(boundaries) - 1)]
    parts: list[np.ndarray] = []
    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        for arr in ex.map(_encode_chunk_worker, tasks):
            parts.append(arr)
    full = np.concatenate(parts) if parts else np.array([], dtype=np.uint16)
    np.save(out_npy, full)
    elapsed = time.perf_counter() - t0
    return {
        "bytes": boundaries[-1],
        "tokens": int(len(full)),
        "bytes_per_token": round(boundaries[-1] / max(1, len(full)), 4),
        "elapsed_sec": round(elapsed, 2),
        "throughput_MB_per_sec": round((boundaries[-1] / 1e6) / max(1e-6, elapsed), 2),
    }


def download_if_missing(url: str, dest: str, gunzip: bool = False) -> None:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"Already exists: {dest} ({os.path.getsize(dest)/1e6:.1f} MB)")
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if gunzip:
        gz_path = dest + ".gz"
        print(f"Downloading {url} -> {gz_path} ...")
        urllib.request.urlretrieve(url, gz_path)
        print(f"Decompressing {gz_path} -> {dest} ...")
        with gzip.open(gz_path, "rb") as f_in, open(dest, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out, length=1024 * 1024)
        os.remove(gz_path)
    else:
        print(f"Downloading {url} -> {dest} ...")
        urllib.request.urlretrieve(url, dest)
    print(f"Done: {dest} ({os.path.getsize(dest)/1e6:.1f} MB)")


def sample_docs(file_path: str, n: int = 10) -> list[str]:
    docs: list[str] = []
    buf = ""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        while len(docs) < n:
            chunk = f.read(65536)
            if not chunk:
                break
            buf += chunk
            parts = buf.split("<|endoftext|>")
            for p in parts[:-1]:
                p = p.strip()
                if p:
                    docs.append(p)
                    if len(docs) >= n:
                        break
            buf = parts[-1]
    return docs[:n]


@app.function(
    image=image,
    cpu=16,
    memory=32768,
    timeout=3600,
    volumes={"/data": vol},
)
def run_bpe_pipeline() -> dict:
    raw_dir = "/data/raw"
    tok_dir = "/data/tokenizers"
    npy_dir = "/data/tokens"
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(tok_dir, exist_ok=True)
    os.makedirs(npy_dir, exist_ok=True)

    ts_train = f"{raw_dir}/TinyStoriesV2-GPT4-train.txt"
    ts_valid = f"{raw_dir}/TinyStoriesV2-GPT4-valid.txt"
    owt_train = f"{raw_dir}/owt_train.txt"
    owt_valid = f"{raw_dir}/owt_valid.txt"

    download_if_missing(
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt",
        ts_train,
    )
    download_if_missing(
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt",
        ts_valid,
    )
    download_if_missing(
        "https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_train.txt.gz",
        owt_train,
        gunzip=True,
    )
    download_if_missing(
        "https://huggingface.co/datasets/stanford-cs336/owt-sample/resolve/main/owt_valid.txt.gz",
        owt_valid,
        gunzip=True,
    )

    results: dict = {
        "file_sizes_bytes": {
            "ts_train": os.path.getsize(ts_train),
            "ts_valid": os.path.getsize(ts_valid),
            "owt_train": os.path.getsize(owt_train),
            "owt_valid": os.path.getsize(owt_valid),
        }
    }

    # 1. Train TinyStories BPE (10,000 vocab) on FULL TinyStoriesV2-GPT4-train.txt
    print("Training TinyStories BPE (10,000 vocab) on full train set...")
    ts_vocab, ts_merges, ts_stats = train_bpe_parallel(
        ts_train, vocab_size=10000, special_tokens=["<|endoftext|>"], num_workers=16
    )
    save_tokenizer(ts_vocab, ts_merges, f"{tok_dir}/ts")
    results["train_bpe_tinystories"] = ts_stats
    print("TinyStories BPE stats:", json.dumps(ts_stats))

    # 2. Train OpenWebText BPE (32,000 vocab) on 500 MB <|endoftext|>-aligned subset of owt_train.txt
    # (500 MB = ~110M tokens, ~120K web documents; keeps pure-Python BPE under ~4 min and <10 GB RAM)
    OWT_BPE_MAX_BYTES = 500 * 1024 * 1024
    print(f"Training OpenWebText BPE (32,000 vocab) on {OWT_BPE_MAX_BYTES/1e6:.0f} MB subset of owt_train.txt...")
    owt_vocab, owt_merges, owt_stats = train_bpe_parallel(
        owt_train, vocab_size=32000, special_tokens=["<|endoftext|>"], num_workers=16, max_bytes=OWT_BPE_MAX_BYTES
    )
    save_tokenizer(owt_vocab, owt_merges, f"{tok_dir}/owt")
    results["train_bpe_expts_owt"] = owt_stats
    print("OWT BPE stats:", json.dumps(owt_stats))

    # 3. Tokenizer experiments (10 sampled documents from each)
    ts_tok = load_tokenizer(f"{tok_dir}/ts")
    owt_tok = load_tokenizer(f"{tok_dir}/owt")

    ts_docs = sample_docs(ts_valid, 10)
    owt_docs = sample_docs(owt_valid, 10)

    def eval_compression(tok, docs):
        total_bytes = sum(len(d.encode("utf-8")) for d in docs)
        t0 = time.perf_counter()
        total_tokens = sum(len(tok.encode(d)) for d in docs)
        elapsed = time.perf_counter() - t0
        return {
            "num_docs": len(docs),
            "total_bytes": total_bytes,
            "total_tokens": total_tokens,
            "bytes_per_token": round(total_bytes / max(1, total_tokens), 4),
            "elapsed_sec": round(elapsed, 4),
        }

    ts_on_ts = eval_compression(ts_tok, ts_docs)
    owt_on_owt = eval_compression(owt_tok, owt_docs)
    ts_on_owt = eval_compression(ts_tok, owt_docs)
    owt_on_ts = eval_compression(owt_tok, ts_docs)

    # Single-process throughput benchmark on 10 MB of TinyStories valid
    with open(ts_valid, "r", encoding="utf-8") as f:
        bench_text = f.read(5 * 1024 * 1024)
    bench_bytes = len(bench_text.encode("utf-8"))
    t_b0 = time.perf_counter()
    bench_ids = ts_tok.encode(bench_text)
    t_b1 = time.perf_counter()
    single_proc_bps = bench_bytes / (t_b1 - t_b0)
    pile_bytes = 825 * (1024 ** 3)  # 825 GiB (also report decimal 825e9)
    pile_hours_1proc = (825e9 / single_proc_bps) / 3600.0

    # Sample token comparison on first OWT doc excerpt
    owt_excerpt = owt_docs[0][:250]
    ts_ids_ex = ts_tok.encode(owt_excerpt)
    owt_ids_ex = owt_tok.encode(owt_excerpt)

    results["tokenizer_experiments"] = {
        "ts_tok_on_ts_10docs": ts_on_ts,
        "owt_tok_on_owt_10docs": owt_on_owt,
        "ts_tok_on_owt_10docs": ts_on_owt,
        "owt_tok_on_ts_10docs": owt_on_ts,
        "single_proc_throughput_bytes_per_sec": round(single_proc_bps, 1),
        "single_proc_throughput_MB_per_sec": round(single_proc_bps / 1e6, 3),
        "pile_825GB_hours_single_proc": round(pile_hours_1proc, 2),
        "pile_825GB_hours_16proc_est": round(pile_hours_1proc / 16.0, 2),
        "owt_excerpt_len_bytes": len(owt_excerpt.encode("utf-8")),
        "owt_excerpt_ts_tokens": len(ts_ids_ex),
        "owt_excerpt_owt_tokens": len(owt_ids_ex),
    }

    # 4. Tokenize datasets into uint16 .npy on Volume
    print("Tokenizing TinyStories train & valid...")
    results["encode_ts_train"] = encode_file_parallel(ts_train, f"{tok_dir}/ts", f"{npy_dir}/ts_train.npy", num_workers=16)
    results["encode_ts_valid"] = encode_file_parallel(ts_valid, f"{tok_dir}/ts", f"{npy_dir}/ts_valid.npy", num_workers=16)

    # For OWT, encode 500 MB of owt_train (~110M tokens, >2.5x our 40.96M training budget) and 25 MB of owt_valid (~5.5M tokens)
    print("Tokenizing OpenWebText train (500 MB) & valid (25 MB)...")
    results["encode_owt_train"] = encode_file_parallel(
        owt_train, f"{tok_dir}/owt", f"{npy_dir}/owt_train.npy", num_workers=16, max_bytes=500 * 1024 * 1024
    )
    results["encode_owt_valid"] = encode_file_parallel(
        owt_valid, f"{tok_dir}/owt", f"{npy_dir}/owt_valid.npy", num_workers=16, max_bytes=25 * 1024 * 1024
    )

    with open("/data/bpe_results.json", "w") as f:
        json.dump(results, f, indent=2)
    vol.commit()
    return results


@app.local_entrypoint()
def main():
    res = run_bpe_pipeline.remote()
    os.makedirs("results", exist_ok=True)
    with open("results/bpe_results.json", "w") as f:
        json.dump(res, f, indent=2)
    print("=== BPE PIPELINE COMPLETE ===")
    print(json.dumps(res, indent=2))

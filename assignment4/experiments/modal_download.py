from __future__ import annotations

import gzip
import json
import time
import urllib.request
from pathlib import Path

import modal

app = modal.App("cs336-a4-download")
vol = modal.Volume.from_name("cs336-a4-data", create_if_missing=True)
image = modal.Image.debian_slim(python_version="3.12")

ROOT = Path("/data")
N_EXTRA_WET = 8


def fetch(url: str, out: Path) -> None:
    if out.exists() and out.stat().st_size > 0:
        print(f"exists {out} {out.stat().st_size}", flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tmp = out.with_suffix(out.suffix + ".tmp")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(out)
    print(f"downloaded {out} {out.stat().st_size} bytes in {time.time() - t0:.1f}s", flush=True)


@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=2, memory=4096)
def download() -> dict:
    info: dict = {}
    base = "https://data.commoncrawl.org/"
    warc_paths = gzip.decompress(
        urllib.request.urlopen(base + "crawl-data/CC-MAIN-2026-12/warc.paths.gz").read()
    ).decode().splitlines()
    wet_paths = gzip.decompress(
        urllib.request.urlopen(base + "crawl-data/CC-MAIN-2026-12/wet.paths.gz").read()
    ).decode().splitlines()
    fetch(base + warc_paths[0], ROOT / "CC" / "example.warc.gz")
    fetch(base + wet_paths[0], ROOT / "CC" / "example.warc.wet.gz")
    # Extra WET files spread across the crawl for the training corpora.
    step = max(1, len(wet_paths) // N_EXTRA_WET)
    extra = [wet_paths[i] for i in range(step // 2, len(wet_paths), step)][:N_EXTRA_WET]
    for p in extra:
        fetch(base + p, ROOT / "CC" / "wet" / p.split("/")[-1])
    info["example_warc"] = warc_paths[0]
    info["example_wet"] = wet_paths[0]
    info["extra_wet"] = extra
    for rel, url in [
        ("classifiers/lid.176.bin", "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"),
        (
            "classifiers/dolma_fasttext_hatespeech_jigsaw_model.bin",
            "https://huggingface.co/allenai/dolma-jigsaw-fasttext-bigrams-hatespeech/resolve/main/model.bin",
        ),
        (
            "classifiers/dolma_fasttext_nsfw_jigsaw_model.bin",
            "https://huggingface.co/allenai/dolma-jigsaw-fasttext-bigrams-nsfw/resolve/main/model.bin",
        ),
        (
            "paloma/tokenized_paloma_c4_100_domains_validation.bin",
            "https://huggingface.co/datasets/brunborg/cs336-a4/resolve/main/tokenized_paloma_c4_100_domains_validation.bin",
        ),
        (
            "wiki/wiki_en_00000.parquet",
            "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.en/train-00000-of-00041.parquet",
        ),
    ]:
        fetch(url, ROOT / rel)
    (ROOT / "download_manifest.json").write_text(json.dumps(info, indent=2))
    vol.commit()
    return info


@app.local_entrypoint()
def main():
    print(json.dumps(download.remote(), indent=2))

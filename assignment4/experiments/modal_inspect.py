from __future__ import annotations

import gzip
import json
from pathlib import Path

import modal

app = modal.App("cs336-a4-inspect")
vol = modal.Volume.from_name("cs336-a4-data")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "fastwarc==0.15.2",
        "warcio",
        "resiliparse",
        "fasttext-wheel",
        "numpy<2",
        "mmh3",
        "nltk",
        "xopen",
        "tldextract",
        "regex",
        "pyarrow",
        "tiktoken",
    )
    .add_local_dir("cs336_data", remote_path="/root/cs336_data")
)
ROOT = Path("/data")


def iter_wet(path: Path):
    from fastwarc.warc import ArchiveIterator, WarcRecordType

    with gzip.open(path, "rb") as f:
        for rec in ArchiveIterator(f, record_types=WarcRecordType.conversion):
            yield rec.headers.get("WARC-Target-URI"), rec.reader.read().decode("utf-8", errors="replace")


def iter_warc_responses(path: Path):
    from fastwarc.warc import ArchiveIterator, WarcRecordType

    with gzip.open(path, "rb") as f:
        for rec in ArchiveIterator(f, record_types=WarcRecordType.response):
            payload = rec.reader.read()
            # Strip HTTP headers
            idx = payload.find(b"\r\n\r\n")
            http_header = payload[:idx].decode("latin-1", errors="replace") if idx >= 0 else ""
            body = payload[idx + 4 :] if idx >= 0 else payload
            yield rec.headers.get("WARC-Target-URI"), rec.headers.get("WARC-Identified-Payload-Type"), http_header, body


@app.function(image=image, volumes={"/data": vol}, timeout=3600, cpu=4, memory=8192)
def inspect() -> dict:
    import sys

    sys.path.insert(0, "/root")
    from cs336_data.extract import extract_text_from_html_bytes

    out: dict = {}
    warc = list(iter_warc_responses(ROOT / "CC" / "example.warc.gz"))
    wet = list(iter_wet(ROOT / "CC" / "example.warc.wet.gz"))
    out["n_warc_responses"] = len(warc)
    out["n_wet_records"] = len(wet)
    first_url, ptype, hdr, body = warc[0]
    out["first"] = {
        "url": first_url,
        "payload_type": ptype,
        "http_header": hdr[:800],
        "html_len": len(body),
        "html_head": body[:3000].decode("utf-8", errors="replace"),
        "our_extract": extract_text_from_html_bytes(body)[:3000],
    }
    out["first_wet"] = {"url": wet[0][0], "text": wet[0][1][:3000]}
    # first 26 WET records (skipping warcinfo already excluded)
    sample = []
    for i, (u, t) in enumerate(wet[:26]):
        sample.append({"idx": i, "url": u, "n_chars": len(t), "text": t[:700]})
    out["first26_wet"] = sample
    # compare extraction on 5 html pages
    wet_by_url = {}
    for u, t in wet:
        wet_by_url.setdefault(u, t)
    comps = []
    for u, ptype, hdr, body in warc[:400]:
        if ptype and "html" not in ptype:
            continue
        if u not in wet_by_url:
            continue
        ours = extract_text_from_html_bytes(body) or ""
        comps.append(
            {
                "url": u,
                "ours_chars": len(ours),
                "wet_chars": len(wet_by_url[u]),
                "ours": ours[:1200],
                "wet": wet_by_url[u][:1200],
            }
        )
        if len(comps) >= 6:
            break
    out["extract_compare"] = comps
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "inspect.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    vol.commit()
    return {"n_warc": len(warc), "n_wet": len(wet), "first_url": first_url}


@app.local_entrypoint()
def main():
    print(inspect.remote())

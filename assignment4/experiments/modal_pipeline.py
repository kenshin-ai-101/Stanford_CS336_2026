from __future__ import annotations

import gzip
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import modal

app = modal.App("cs336-a4-pipeline")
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
        "pyarrow==17.0.0",
        "tiktoken",
    )
    .add_local_dir("cs336_data", remote_path="/root/cs336_data")
)
ROOT = Path("/data")
RES = ROOT / "results"
SEED = 336


def wet_paths() -> list[Path]:
    return [ROOT / "CC" / "example.warc.wet.gz"] + sorted((ROOT / "CC" / "wet").glob("*.warc.wet.gz"))


def iter_wet(path: Path):
    from fastwarc.warc import ArchiveIterator, WarcRecordType

    with gzip.open(path, "rb") as f:
        for rec in ArchiveIterator(f, record_types=WarcRecordType.conversion):
            yield rec.headers.get("WARC-Target-URI") or "", rec.reader.read().decode("utf-8", errors="replace")


def domain_of(url: str) -> str:
    m = re.match(r"https?://([^/:]+)", url or "")
    return m.group(1).lower() if m else ""


def excerpt(text: str, n: int = 500) -> str:
    return re.sub(r"\s+", " ", text).strip()[:n]


def nbytes(docs) -> int:
    return sum(len(d["text"].encode("utf-8")) for d in docs)


@app.function(image=image, volumes={"/data": vol}, timeout=4 * 3600, cpu=8, memory=32768)
def run_pipeline() -> dict:
    import sys

    sys.path.insert(0, "/root")
    import os
    import shutil as _sh

    import numpy as np
    import pyarrow.parquet as pq
    import tiktoken
    from fastwarc.warc import ArchiveIterator, WarcRecordType

    from cs336_data.deduplication import exact_line_deduplication, minhash_deduplication
    from cs336_data.extract import extract_text_from_html_bytes
    from cs336_data.langid import identify_language
    from cs336_data.pii import mask_emails, mask_ips, mask_phone_numbers
    from cs336_data.quality import gopher_quality_filter, train_quality_classifier
    from cs336_data.toxicity import classify_nsfw, classify_toxic_speech

    Path("/shared-data/classifiers").mkdir(parents=True, exist_ok=True)
    for name in os.listdir(ROOT / "classifiers"):
        dst = Path("/shared-data/classifiers") / name
        if not dst.exists():
            _sh.copy2(ROOT / "classifiers" / name, dst)
    RES.mkdir(exist_ok=True)
    rng = random.Random(SEED)
    R: dict = {"seed": SEED}
    t_all = time.time()

    # ---------------- Load WET documents ----------------
    t0 = time.time()
    docs = []
    per_file = {}
    for p in wet_paths():
        n0 = len(docs)
        for url, text in iter_wet(p):
            docs.append({"url": url, "text": text, "file": p.name})
        per_file[p.name] = len(docs) - n0
    R["wet_files"] = per_file
    R["n_raw_docs"] = len(docs)
    R["raw_bytes"] = nbytes(docs)
    R["load_seconds"] = time.time() - t0
    print(f"loaded {len(docs)} docs in {R['load_seconds']:.1f}s", flush=True)

    # ---------------- WARC extraction comparison ----------------
    t0 = time.time()
    warc_docs = []
    n_nonhtml = 0
    with gzip.open(ROOT / "CC" / "example.warc.gz", "rb") as f:
        for rec in ArchiveIterator(f, record_types=WarcRecordType.response):
            payload = rec.reader.read()
            idx = payload.find(b"\r\n\r\n")
            http_header = payload[:idx].decode("latin-1", errors="replace") if idx >= 0 else ""
            body = payload[idx + 4 :] if idx >= 0 else payload
            ctype = ""
            for line in http_header.split("\r\n"):
                if line.lower().startswith("content-type:"):
                    ctype = line.split(":", 1)[1].strip().lower()
            if "html" not in ctype and not body.lstrip()[:200].lower().startswith((b"<!doctype html", b"<html")):
                n_nonhtml += 1
                continue
            try:
                text = extract_text_from_html_bytes(body) or ""
            except Exception:  # noqa: BLE001 - keep going on malformed HTML
                text = ""
            warc_docs.append({"url": rec.headers.get("WARC-Target-URI") or "", "text": text, "ctype": ctype})
    R["warc_extract_seconds"] = time.time() - t0
    wet_example = {d["url"]: d["text"] for d in docs if d["file"] == "example.warc.wet.gz"}
    ratios = []
    identical = 0
    matched = 0
    for d in warc_docs:
        w = wet_example.get(d["url"])
        if w is None:
            continue
        matched += 1
        if w.strip() == d["text"].strip():
            identical += 1
        ratios.append((len(d["text"]), len(w)))
    R["extraction"] = {
        "warc_html_responses": len(warc_docs),
        "warc_non_html_responses": n_nonhtml,
        "matched_with_wet": matched,
        "identical_text": identical,
        "mean_chars_ours": float(np.mean([a for a, b in ratios])) if ratios else None,
        "mean_chars_wet": float(np.mean([b for a, b in ratios])) if ratios else None,
        "median_chars_ours": float(np.median([a for a, b in ratios])) if ratios else None,
        "median_chars_wet": float(np.median([b for a, b in ratios])) if ratios else None,
        "ours_longer_frac": float(np.mean([a > b for a, b in ratios])) if ratios else None,
        "extract_docs_per_sec": len(warc_docs) / R["warc_extract_seconds"],
    }
    print("extraction", R["extraction"], flush=True)
    (RES / "checkpoint_partial.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    vol.commit()

    # ---------------- Language ID ----------------
    t0 = time.time()
    for d in docs:
        lang, score = identify_language(d["text"])
        d["lang"], d["lang_score"] = lang, score
    R["langid_seconds"] = time.time() - t0
    lang_counts = Counter(d["lang"] for d in docs)
    R["lang_distribution_top15"] = lang_counts.most_common(15)
    R["n_langs"] = len(lang_counts)
    en_any = [d for d in docs if d["lang"] == "en"]
    R["lang_thresholds"] = {
        str(th): {
            "docs": sum(1 for d in en_any if d["lang_score"] >= th),
            "frac_of_all": sum(1 for d in en_any if d["lang_score"] >= th) / len(docs),
        }
        for th in (0.0, 0.3, 0.5, 0.65, 0.7, 0.8, 0.9, 0.95)
    }
    # WARC-extracted sample for manual audit
    warc_valid = [d for d in warc_docs if d["text"].strip()]
    sample = rng.sample(warc_valid, 20)
    audit = []
    for d in sample:
        lang, score = identify_language(d["text"])
        audit.append({"url": d["url"], "pred": lang, "score": score, "excerpt": excerpt(d["text"], 400)})
    R["langid_audit_warc_sample"] = audit
    # borderline english predictions
    borderline = [d for d in en_any if d["lang_score"] < 0.7]
    R["langid_borderline_en_examples"] = [
        {"url": d["url"], "score": d["lang_score"], "excerpt": excerpt(d["text"], 300)}
        for d in rng.sample(borderline, min(8, len(borderline)))
    ]
    non_en_high = [d for d in docs if d["lang"] != "en" and d["lang_score"] > 0.9]
    R["langid_nonenglish_examples"] = [
        {"url": d["url"], "pred": d["lang"], "score": d["lang_score"], "excerpt": excerpt(d["text"], 200)}
        for d in rng.sample(non_en_high, 6)
    ]
    print("lang", R["lang_distribution_top15"][:6], R["lang_thresholds"], flush=True)
    (RES / "checkpoint_partial.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    vol.commit()

    LANG_TH = 0.65
    english = [d for d in en_any if d["lang_score"] >= LANG_TH]
    R["lang_threshold_chosen"] = LANG_TH

    # ---------------- Gopher ----------------
    t0 = time.time()
    gopher_fail_reasons = Counter()
    word_re = re.compile(r"\w+")
    alpha_re = re.compile(r"[A-Za-z]")
    gopher_pass = []
    gopher_fail = []
    for d in english:
        ok = gopher_quality_filter(d["text"])
        d["gopher"] = ok
        if ok:
            gopher_pass.append(d)
            continue
        gopher_fail.append(d)
        words = word_re.findall(d["text"])
        nw = len(words)
        reasons = []
        if nw < 50:
            reasons.append("too_short_<50_words")
        if nw > 100_000:
            reasons.append("too_long_>100k_words")
        if nw:
            mwl = sum(len(w) for w in words) / nw
            if mwl < 3.0 or mwl > 10.0:
                reasons.append("mean_word_length_outside_3_10")
            if sum(1 for w in words if alpha_re.search(w)) / nw < 0.8:
                reasons.append("alpha_word_ratio_<0.8")
        lines = d["text"].splitlines()
        if lines and sum(1 for ln in lines if ln.rstrip().endswith("...")) / len(lines) > 0.30:
            reasons.append("ellipsis_lines_>30%")
        d["gopher_reasons"] = reasons
        for r_ in reasons:
            gopher_fail_reasons[r_] += 1
    R["gopher_seconds"] = time.time() - t0
    R["gopher"] = {
        "input_docs": len(english),
        "passed": len(gopher_pass),
        "failed": len(gopher_fail),
        "fail_reasons_multilabel": dict(gopher_fail_reasons),
    }
    audit_pool = rng.sample(english, 20)
    R["gopher_audit"] = [
        {
            "url": d["url"],
            "passes": d["gopher"],
            "reasons": d.get("gopher_reasons", []),
            "n_words": len(word_re.findall(d["text"])),
            "excerpt": excerpt(d["text"], 350),
        }
        for d in audit_pool
    ]
    print("gopher", R["gopher"], flush=True)
    (RES / "checkpoint_partial.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    vol.commit()

    # ---------------- Harmful content ----------------
    t0 = time.time()
    for d in english:
        nl, ns = classify_nsfw(d["text"])
        tl, ts = classify_toxic_speech(d["text"])
        d["nsfw_label"], d["nsfw_score"] = nl, ns
        d["toxic_label"], d["toxic_score"] = tl, ts
    R["harmful_seconds"] = time.time() - t0
    R["harmful_on_english"] = {
        "n": len(english),
        "nsfw_top1": sum(1 for d in english if d["nsfw_label"] == "nsfw"),
        "toxic_top1": sum(1 for d in english if d["toxic_label"] == "toxic"),
        "nsfw_flag_by_threshold": {
            str(th): sum(1 for d in english if d["nsfw_label"] == "nsfw" and d["nsfw_score"] >= th)
            for th in (0.5, 0.7, 0.8, 0.9, 0.95)
        },
        "toxic_flag_by_threshold": {
            str(th): sum(1 for d in english if d["toxic_label"] == "toxic" and d["toxic_score"] >= th)
            for th in (0.5, 0.7, 0.8, 0.9, 0.95)
        },
    }
    hs = rng.sample(english, 20)
    R["harmful_audit"] = [
        {
            "url": d["url"],
            "nsfw": [d["nsfw_label"], d["nsfw_score"]],
            "toxic": [d["toxic_label"], d["toxic_score"]],
            "excerpt": excerpt(d["text"], 300),
        }
        for d in hs
    ]
    flagged = [d for d in english if d["nsfw_label"] == "nsfw" or d["toxic_label"] == "toxic"]
    R["harmful_flagged_examples"] = [
        {
            "url": d["url"],
            "nsfw": [d["nsfw_label"], d["nsfw_score"]],
            "toxic": [d["toxic_label"], d["toxic_score"]],
            "excerpt": excerpt(d["text"], 300),
        }
        for d in sorted(flagged, key=lambda d: -max(d["nsfw_score"] if d["nsfw_label"] == "nsfw" else 0, d["toxic_score"] if d["toxic_label"] == "toxic" else 0))[:25]
    ]
    print("harmful", R["harmful_on_english"], flush=True)
    (RES / "checkpoint_partial.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    vol.commit()

    # ---------------- PII ----------------
    t0 = time.time()
    pii_counts = Counter()
    pii_docs = Counter()
    pii_examples = {"email": [], "phone": [], "ip": []}
    for d in english:
        t1, c1 = mask_emails(d["text"])
        t2, c2 = mask_phone_numbers(t1)
        t3, c3 = mask_ips(t2)
        d["pii"] = (c1, c2, c3)
        pii_counts["email"] += c1
        pii_counts["phone"] += c2
        pii_counts["ip"] += c3
        pii_docs["email"] += c1 > 0
        pii_docs["phone"] += c2 > 0
        pii_docs["ip"] += c3 > 0
        for kind, before, after, c in (("email", d["text"], t1, c1), ("phone", t1, t2, c2), ("ip", t2, t3, c3)):
            if c > 0 and len(pii_examples[kind]) < 400:
                tok = {"email": "|||EMAIL_ADDRESS|||", "phone": "|||PHONE_NUMBER|||", "ip": "|||IP_ADDRESS|||"}[kind]
                pos = after.find(tok)
                # recover original span approximately by diff
                orig_snip = before[max(0, pos - 60) : pos + 80]
                pii_examples[kind].append({"url": d["url"], "context_before": orig_snip.replace("\n", " ")})
    R["pii_seconds"] = time.time() - t0
    R["pii"] = {
        "english_docs": len(english),
        "replacements": dict(pii_counts),
        "docs_with_replacement": dict(pii_docs),
    }
    R["pii_examples"] = {k: rng.sample(v, min(20, len(v))) for k, v in pii_examples.items()}
    print("pii", R["pii"], flush=True)
    (RES / "checkpoint_partial.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    vol.commit()

    # ---------------- Quality classifier ----------------
    t0 = time.time()
    table = pq.read_table(ROOT / "wiki" / "wiki_en_00000.parquet", columns=["title", "text"])
    wiki_texts = table.column("text").to_pylist()
    wiki_titles = table.column("title").to_pylist()
    R["wiki_shard_articles"] = len(wiki_texts)
    idx = list(range(len(wiki_texts)))
    rng.shuffle(idx)
    pos = []
    for i in idx:
        t = wiki_texts[i]
        if len(t) < 1000:
            continue
        if not gopher_quality_filter(t):
            continue
        lang, sc = identify_language(t)
        if lang != "en" or sc < 0.65:
            continue
        pos.append((wiki_titles[i], t))
        if len(pos) >= 12000:
            break
    # negatives: random CC WET docs (raw, any language), excluding docs that are near-empty
    neg_pool = [d for d in docs if len(d["text"]) >= 200]
    neg = rng.sample(neg_pool, 12000)
    R["quality_data"] = {"positives_wikipedia": len(pos), "negatives_random_cc": len(neg)}

    def ft_line(label, text):
        return f"__label__{label} " + re.sub(r"\s+", " ", text).strip()

    n_test = 2000
    pos_test, pos_train = pos[:n_test], pos[n_test:]
    neg_test, neg_train = neg[:n_test], neg[n_test:]
    train_lines = [ft_line("wiki", t) for _, t in pos_train] + [ft_line("cc", d["text"]) for d in neg_train]
    rng.shuffle(train_lines)
    qdir = ROOT / "quality"
    qdir.mkdir(exist_ok=True)
    (qdir / "train.txt").write_text("\n".join(train_lines) + "\n")
    import fasttext

    model_path = qdir / "quality_classifier.bin"
    train_quality_classifier(qdir / "train.txt", model_path, epoch=10, lr=0.5, word_ngrams=2, dim=64)
    qmodel = fasttext.load_model(str(model_path))
    R["quality_train_seconds"] = time.time() - t0

    def wiki_prob(text: str) -> float:
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return 0.0
        labels, scores = qmodel.predict(cleaned, k=2)
        for lb, sc in zip(labels, scores):
            if lb == "__label__wiki":
                return float(min(sc, 1.0))
        return 0.0

    test_scores = [wiki_prob(t) for _, t in pos_test] + [wiki_prob(d["text"]) for d in neg_test]
    test_labels = [1] * len(pos_test) + [0] * len(neg_test)
    sweep = []
    for th in [i / 20 for i in range(1, 20)]:
        tp = sum(1 for s, y in zip(test_scores, test_labels) if s >= th and y == 1)
        fp = sum(1 for s, y in zip(test_scores, test_labels) if s >= th and y == 0)
        fn = sum(1 for s, y in zip(test_scores, test_labels) if s < th and y == 1)
        tn = sum(1 for s, y in zip(test_scores, test_labels) if s < th and y == 0)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        sweep.append({"threshold": th, "precision": prec, "recall": rec, "f1": f1, "accuracy": (tp + tn) / len(test_labels)})
    # ROC AUC via rank statistic
    order = np.argsort(test_scores)
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    labels_arr = np.array(test_labels)
    npos = labels_arr.sum()
    nneg = len(labels_arr) - npos
    auc = float((ranks[labels_arr == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    best = max(sweep, key=lambda x: x["f1"])
    R["quality_eval"] = {"sweep": sweep, "roc_auc": auc, "best_f1": best, "n_test_pos": len(pos_test), "n_test_neg": len(neg_test)}
    bins = np.linspace(0, 1, 21)
    R["quality_eval"]["hist_pos"] = np.histogram([s for s, y in zip(test_scores, test_labels) if y == 1], bins=bins)[0].tolist()
    R["quality_eval"]["hist_neg"] = np.histogram([s for s, y in zip(test_scores, test_labels) if y == 0], bins=bins)[0].tolist()
    print("quality eval", best, "auc", auc, flush=True)
    (RES / "checkpoint_partial.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
    vol.commit()

    # score English docs
    t0 = time.time()
    for d in english:
        d["qscore"] = wiki_prob(d["text"])
    R["quality_scoring_seconds"] = time.time() - t0
    srt = sorted(english, key=lambda d: -d["qscore"])
    R["quality_top_examples"] = [{"url": d["url"], "qscore": d["qscore"], "excerpt": excerpt(d["text"], 350)} for d in srt[:8]]
    R["quality_bottom_examples"] = [{"url": d["url"], "qscore": d["qscore"], "excerpt": excerpt(d["text"], 350)} for d in srt[-8:]]
    R["quality_score_hist_english"] = np.histogram([d["qscore"] for d in english], bins=bins)[0].tolist()
    R["quality_pass_by_threshold"] = {
        str(th): sum(1 for d in english if d["qscore"] >= th) for th in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    }
    # fixture sanity
    fx = {}
    R["quality_fixture_note"] = fx

    # ---------------- Full funnel ----------------
    HARM_TH = 0.8
    funnel = []

    def stage(name, ds, t_stage):
        funnel.append(
            {
                "stage": name,
                "docs": len(ds),
                "bytes": nbytes(ds),
                "retention_vs_raw_docs": len(ds) / len(docs),
                "seconds": t_stage,
            }
        )

    stage("Raw CC WET documents (text extraction already applied by CC)", docs, R["load_seconds"])
    stage(f"Language ID: English with p >= {LANG_TH}", english, R["langid_seconds"])
    stage("Gopher quality rules", gopher_pass, R["gopher_seconds"])
    t0 = time.time()
    harmless = [
        d
        for d in gopher_pass
        if not (d["nsfw_label"] == "nsfw" and d["nsfw_score"] >= HARM_TH)
        and not (d["toxic_label"] == "toxic" and d["toxic_score"] >= HARM_TH)
    ]
    stage(f"NSFW/toxic filter (drop if flagged with p >= {HARM_TH})", harmless, R["harmful_seconds"])
    # Threshold calibration: choose the threshold whose retention of the
    # post-harmful-filter English docs is closest to 18% (target band 10%-25%).
    sensitivity = []
    for th in [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.04] + [i / 100 for i in range(5, 100, 5)]:
        kept_n = sum(1 for d in harmless if d["qscore"] >= th)
        sensitivity.append(
            {
                "threshold": th,
                "kept_docs": kept_n,
                "retention_of_harmless": kept_n / len(harmless) if harmless else 0.0,
                "bytes": nbytes([d for d in harmless if d["qscore"] >= th]),
            }
        )
    in_band = [x for x in sensitivity if 0.10 <= x["retention_of_harmless"] <= 0.25]
    pool = in_band or sensitivity
    Q_TH = min(pool, key=lambda x: abs(x["retention_of_harmless"] - 0.18))["threshold"]
    R["quality_threshold_sensitivity_harmless"] = sensitivity
    _qs = np.array(sorted(d["qscore"] for d in harmless))
    R["quality_score_quantiles_harmless"] = {str(q): float(np.quantile(_qs, q)) for q in (0.5, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99)}
    R["quality_score_exactly_zero_frac_harmless"] = float(np.mean(_qs <= 1e-6))
    R["quality_threshold_chosen"] = Q_TH
    print("quality threshold sensitivity", sensitivity, "chosen", Q_TH, flush=True)
    (RES / "checkpoint_pre_funnel.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
    vol.commit()
    quality_kept = [d for d in harmless if d["qscore"] >= Q_TH]
    stage(f"Quality classifier (keep wiki-prob >= {Q_TH})", quality_kept, R["quality_scoring_seconds"])

    # PII masking (modifies, keeps docs)
    t0 = time.time()
    masked = []
    mask_counts = Counter()
    for d in quality_kept:
        t1, c1 = mask_emails(d["text"])
        t2, c2 = mask_phone_numbers(t1)
        t3, c3 = mask_ips(t2)
        mask_counts["email"] += c1
        mask_counts["phone"] += c2
        mask_counts["ip"] += c3
        masked.append({"url": d["url"], "text": t3, "qscore": d["qscore"]})
    t_pii = time.time() - t0
    stage("PII masking (emails, phones, IPs replaced)", masked, t_pii)
    R["pii_in_pipeline"] = dict(mask_counts)

    # Dedup: one file per document
    work = Path("/tmp/dedup")
    import shutil

    shutil.rmtree(work, ignore_errors=True)
    (work / "in").mkdir(parents=True)
    in_files = []
    for i, d in enumerate(masked):
        fp = work / "in" / f"doc{i:06d}.txt"
        fp.write_text(d["text"])
        in_files.append(fp)
    t0 = time.time()
    exact_line_deduplication(in_files, work / "exact")
    t_exact = time.time() - t0
    exact_docs = []
    lines_before = sum(len(d["text"].splitlines()) for d in masked)
    lines_after = 0
    emptied = 0
    for i, fp in enumerate(in_files):
        txt = (work / "exact" / fp.name).read_text()
        lines_after += len(txt.splitlines())
        if len(txt.split()) < 20:
            emptied += 1
            continue
        exact_docs.append({"url": masked[i]["url"], "text": txt, "name": fp.name, "qscore": masked[i]["qscore"]})
    R["exact_dedup"] = {
        "input_docs": len(masked),
        "seconds": t_exact,
        "lines_before": lines_before,
        "lines_after": lines_after,
        "line_retention": lines_after / lines_before if lines_before else None,
        "bytes_before": nbytes(masked),
        "bytes_after_including_emptied": sum((work / "exact" / fp.name).stat().st_size for fp in in_files),
        "docs_dropped_as_near_empty_after_line_removal": emptied,
        "docs_per_sec": len(masked) / t_exact if t_exact else None,
    }
    R["exact_dedup"]["byte_retention_including_emptied"] = R["exact_dedup"]["bytes_after_including_emptied"] / R["exact_dedup"]["bytes_before"]
    stage("Exact line deduplication (drop docs left with < 20 words)", exact_docs, t_exact)
    print("exact", R["exact_dedup"], flush=True)

    # MinHash: each doc is a file
    mh_in = [work / "exact" / d["name"] for d in exact_docs]
    NUM_HASHES, NUM_BANDS, NGRAMS, JACC = 128, 16, 5, 0.8
    t0 = time.time()
    minhash_deduplication(mh_in, NUM_HASHES, NUM_BANDS, NGRAMS, JACC, work / "minhash")
    t_mh = time.time() - t0
    final_docs = []
    for d in exact_docs:
        fp = work / "minhash" / d["name"]
        if fp.exists():
            final_docs.append(d)
    removed_mh = [d for d in exact_docs if not (work / "minhash" / d["name"]).exists()]
    R["minhash"] = {
        "params": {"num_hashes": NUM_HASHES, "num_bands": NUM_BANDS, "ngrams": NGRAMS, "jaccard_threshold": JACC},
        "input_docs": len(exact_docs),
        "kept_docs": len(final_docs),
        "removed_docs": len(removed_mh),
        "doc_retention": len(final_docs) / len(exact_docs) if exact_docs else None,
        "bytes_before": nbytes(exact_docs),
        "bytes_after": nbytes(final_docs),
        "seconds": t_mh,
        "docs_per_sec": len(exact_docs) / t_mh if t_mh else None,
        "removed_examples": [{"url": d["url"], "excerpt": excerpt(d["text"], 300)} for d in rng.sample(removed_mh, min(6, len(removed_mh)))],
    }
    R["minhash"]["byte_retention"] = R["minhash"]["bytes_after"] / R["minhash"]["bytes_before"] if exact_docs else None
    stage("MinHash + LSH fuzzy document deduplication", final_docs, t_mh)
    R["funnel"] = funnel
    R["pipeline_seconds_total"] = time.time() - t_all
    print("funnel", json.dumps(funnel, indent=1), flush=True)

    # dedup on the unfiltered English baseline too, for reference (exact doc-level duplicates)
    eng_texts = Counter(re.sub(r"\s+", " ", d["text"]).strip() for d in english)
    R["english_exact_duplicate_docs"] = sum(c - 1 for c in eng_texts.values() if c > 1)

    # ---------------- Corpora + tokenization ----------------
    enc = tiktoken.get_encoding("gpt2")
    corpus_dir = ROOT / "corpora"
    corpus_dir.mkdir(exist_ok=True)

    def write_corpus(name, ds):
        t0 = time.time()
        ids_all = []
        with gzip.open(corpus_dir / f"{name}.jsonl.gz", "wt") as f:
            for d in ds:
                f.write(json.dumps({"url": d["url"], "text": d["text"]}, ensure_ascii=False) + "\n")
        for d in ds:
            ids_all.extend(enc.encode_ordinary(d["text"]))
            ids_all.append(enc.eot_token)
        arr = np.array(ids_all, dtype=np.uint16)
        arr.tofile(corpus_dir / f"{name}.bin")
        return {"docs": len(ds), "tokens": int(arr.size), "bytes": nbytes(ds), "seconds": time.time() - t0}

    R["corpora"] = {
        "unfiltered_english": write_corpus("unfiltered_english", english),
        "filtered": write_corpus("filtered_dedup", final_docs),
        "raw_all_wet": {"docs": len(docs), "bytes": nbytes(docs)},
    }
    import shutil as _sh2

    _sh2.copy2(ROOT / "paloma" / "tokenized_paloma_c4_100_domains_validation.bin", corpus_dir / "paloma_c4_100_domains.bin")
    pal = np.fromfile(corpus_dir / "paloma_c4_100_domains.bin", dtype=np.uint16)
    R["corpora"]["paloma_c4_100_domains_validation"] = {"tokens": int(pal.size), "source": "brunborg/cs336-a4 mirror of tokenized Paloma C4 100 domains validation"}
    vol.commit()
    print("corpora", R["corpora"], flush=True)

    # inspection samples
    R["filtered_random5"] = [
        {"url": d["url"], "qscore": d["qscore"], "n_chars": len(d["text"]), "excerpt": excerpt(d["text"], 600)}
        for d in rng.sample(final_docs, min(5, len(final_docs)))
    ]
    removed_pool = []
    for d in docs:
        if d["lang"] != "en" or d["lang_score"] < LANG_TH:
            removed_pool.append((d, "language ID (not English)"))
        elif not d.get("gopher", False):
            removed_pool.append((d, "Gopher quality rules: " + ", ".join(d.get("gopher_reasons", []))))
        elif (d["nsfw_label"] == "nsfw" and d["nsfw_score"] >= HARM_TH) or (d["toxic_label"] == "toxic" and d["toxic_score"] >= HARM_TH):
            removed_pool.append((d, "NSFW/toxic filter"))
        elif d["qscore"] < Q_TH:
            removed_pool.append((d, f"quality classifier (wiki-prob {d['qscore']:.3f})"))
    # plus dedup removals
    kept_names = {d["name"] for d in final_docs}
    dedup_removed = [d for d in exact_docs if d["name"] not in kept_names]
    R["removed_counts_by_stage"] = dict(Counter(r_ for _, r_ in removed_pool))
    picks = []
    by_stage = {}
    for d, reason in removed_pool:
        key = reason.split(":")[0].split(" (")[0]
        by_stage.setdefault(key, []).append((d, reason))
    for key, lst in by_stage.items():
        d, reason = rng.choice(lst)
        picks.append({"url": d["url"], "removed_by": reason, "excerpt": excerpt(d["text"], 450)})
    if dedup_removed:
        d = rng.choice(dedup_removed)
        picks.append({"url": d["url"], "removed_by": "MinHash fuzzy deduplication", "excerpt": excerpt(d["text"], 450)})
    R["removed_examples"] = picks
    R["removed_by_stage_counts"] = {k: len(v) for k, v in by_stage.items()}

    (RES / "pipeline_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False))
    vol.commit()
    return {"funnel": funnel, "corpora": R["corpora"], "total_seconds": R["pipeline_seconds_total"]}


@app.local_entrypoint()
def main():
    print(json.dumps(run_pipeline.remote(), indent=1))

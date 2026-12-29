from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def recover(path, prefix="RESULT_JSON "):
    out = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text(errors="replace").splitlines():
        if prefix in line:
            item = json.loads(line.split(prefix, 1)[1])
            if prefix == "RESULT_JSON ":
                out[item["key"]] = item["value"]
            else:
                out.setdefault("profiles", {})[item["key"]] = item["value"]
    return out


def main():
    data = load("/tmp/a2_partial.json")
    sup = load("/tmp/a2_supplement.json") or recover("/tmp/a2_supplement.log")
    data["toy_model_autocast"] = sup["toy_model_autocast"]
    data["warmup_sensitivity"] = sup["warmup_sensitivity"]
    data["memory_profiling"]["active_timeline_xl_bf16_512"] = sup["memory_timeline"]
    data["memory_profiling"]["block_memory"] = sup["block_memory"]
    data["gradient_checkpointing"].update(sup["gradient_checkpointing_extra"])
    data["pytorch_attention_and_compile"]["full_model_bf16"] = sup.get("compiled_full_model_bf16", {})

    clean = load("/tmp/a2_clean_profile.json")
    if clean is None:
        clean = recover("/tmp/a2_clean_profile.log", "PROFILE_JSON ")
    if clean and clean.get("profiles"):
        data["cuda_profiler"] = clean["profiles"]
        data["meta"]["sources"]["cuda_profiler"] = "Clean filtered torch.profiler run."
    else:
        data["cuda_profiler"] = sup["cuda_profiler"]
        data["meta"]["sources"]["cuda_profiler"] = "Supplementary run; profiler totals include GPU annotation ranges."

    data["meta"]["attention_gpu_seconds"] = load("/tmp/a2_attention_saved.json")["gpu_seconds"]
    if "meta_supplement" in sup:
        data["meta"].update({k: v for k, v in sup["meta_supplement"].items() if k != "gpu_seconds"})
        data["meta"]["supplement_gpu_seconds"] = sup["meta_supplement"]["gpu_seconds"]
    if clean and "meta" in clean:
        data["meta"]["clean_profile_gpu_seconds"] = clean["meta"]["gpu_seconds"]
    (RESULTS / "single_gpu_benchmarks.json").write_text(json.dumps(data, indent=2))

    flat = load("/tmp/a2_flat.json")
    if flat is not None:
        p = RESULTS / "multi_gpu_benchmarks.json"
        multi = json.loads(p.read_text())
        multi["flat_ddp_medium"] = flat
        p.write_text(json.dumps(multi, indent=2))
    print("Merged benchmark results.")


if __name__ == "__main__":
    main()

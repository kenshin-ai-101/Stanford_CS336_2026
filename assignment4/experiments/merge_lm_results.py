"""Merge the per-corpus LM training results into results/lm_training.json."""

import json
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    merged = None
    for name in ("unfiltered_english", "filtered_dedup"):
        d = json.loads((RES / f"lm_training_{name}.json").read_text())
        if d["runs"][name]["status"] != "completed":
            raise RuntimeError(f"{name} did not complete: {d['runs'][name]['status']}")
        if merged is None:
            merged = d
        else:
            for k in ("model_config", "batch_size", "steps", "seed", "learning_rate", "eval_windows"):
                if d[k] != merged[k]:
                    raise RuntimeError(f"Mismatched configuration for {k}")
            merged["runs"].update(d["runs"])
    (RES / "lm_training.json").write_text(json.dumps(merged, indent=2))


if __name__ == "__main__":
    main()

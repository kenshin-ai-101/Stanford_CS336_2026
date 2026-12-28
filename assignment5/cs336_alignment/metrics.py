from __future__ import annotations

import re
from typing import Any


def parse_mmlu_response(
    mmlu_example: dict[str, Any],
    model_output: str,
) -> str | None:
    """Parse an MMLU model output into one of 'A', 'B', 'C', 'D', or None."""
    del mmlu_example
    if not model_output:
        return None

    patterns = [
        r"(?:the\s+)?(?:correct\s+)?answer\s+is\s*[:\(]?\s*([ABCD])\b",
        r"(?:option|choice)\s*[:\(]?\s*([ABCD])\b",
        r"^\s*\(?([ABCD])\)?[\.\):]?\s*$",
    ]
    for pattern in patterns:
        match = re.search(pattern, model_output, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()

    return None


def parse_gsm8k_response(model_output: str) -> str | None:
    """Parse a GSM8K model output by taking the last number that occurs."""
    if not model_output:
        return None

    matches = re.findall(r"-?\d+(?:,\d+)*(?:\.\d+)?", model_output)
    if not matches:
        return None

    return matches[-1].replace(",", "")

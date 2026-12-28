from __future__ import annotations

from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding


def extract_text_from_html_bytes(html_bytes: bytes) -> str | None:
    """Decode raw HTML bytes (auto-detecting non-UTF-8 encodings) and extract plain text."""
    try:
        html_str = html_bytes.decode("utf-8")
    except UnicodeDecodeError:
        encoding = detect_encoding(html_bytes) or "utf-8"
        try:
            html_str = html_bytes.decode(encoding, errors="replace")
        except LookupError:
            html_str = html_bytes.decode("utf-8", errors="replace")
    return extract_plain_text(html_str)

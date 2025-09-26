from __future__ import annotations

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse long whitespace
    s = "\n".join(line.strip() for line in s.split("\n"))
    s = " ".join(s.split())
    return s.strip()
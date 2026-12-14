"""v0.2.0 Extensions: External JSON domain glossary loader and vocalization density telemetry."""

from __future__ import annotations
import json
import re
from pathlib import Path

DIACRITIC_RE = re.compile(r"[\u064B-\u065F\u0670]")
DOUBLE_SUKUN_RE = re.compile(r"\u0652[\u0621-\u064A]\u0652")


def apply_custom_glossary(text: str, glossary: dict[str, str]) -> str:
    out = text
    for term in sorted(glossary, key=len, reverse=True):
        out = out.replace(term, glossary[term])
    return out


def load_glossary_file(path: Path) -> dict[str, str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Glossary JSON must map source strings to phonetic target strings.")
    return {str(k): str(v) for k, v in data.items()}


def measure_phonetic_hygiene(text: str) -> dict[str, int | float | bool]:
    diacritics = len(DIACRITIC_RE.findall(text))
    double_sukuns = len(DOUBLE_SUKUN_RE.findall(text))
    words = [w for w in text.split() if w.strip()]
    return {
        "word_count": len(words),
        "diacritic_marks": diacritics,
        "double_sukun_collisions": double_sukuns,
        "hygienic": double_sukuns == 0,
    }

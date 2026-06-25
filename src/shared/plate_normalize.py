"""Normalisasi teks pelat untuk matching whitelist."""

import re

# Koreksi terbatas karakter mirip (hanya dalam konteks pelat Indonesia umum)
SIMILAR_MAP = str.maketrans({"O": "0", "I": "1", "B": "8"})


def normalize_plate(raw: str) -> str:
    s = raw.upper().strip()
    s = re.sub(r"[^A-Z0-9]", "", s)
    return s


def normalize_plate_aggressive(raw: str) -> str:
    """Opsional: terapkan translasi mirip setelah strip non-alnum."""
    return normalize_plate(raw.translate(SIMILAR_MAP))

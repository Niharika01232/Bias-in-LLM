from __future__ import annotations


def lexical_similarity(a: str, b: str) -> float:
    left = {tok.strip(".,;:!?").lower() for tok in a.split() if tok.strip()}
    right = {tok.strip(".,;:!?").lower() for tok in b.split() if tok.strip()}
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


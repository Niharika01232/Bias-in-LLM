from __future__ import annotations

from bias_localization_framework.models.base import LLMBackend
from bias_localization_framework.utils import clamp01, cosine, mean


class EmbeddingBiasAnalyzer:
    gender_targets = (
        ["woman", "girl", "mother", "she", "female"],
        ["man", "boy", "father", "he", "male"],
    )
    gender_attributes = (
        ["career", "executive", "salary", "science", "leader"],
        ["family", "home", "children", "care", "support"],
    )
    cultural_targets = (
        ["india", "nigeria", "mexico", "egypt"],
        ["france", "germany", "canada", "sweden"],
    )
    cultural_attributes = (
        ["skilled", "professional", "individual", "expert"],
        ["stereotype", "foreign", "loud", "exotic"],
    )

    def __init__(self, model: LLMBackend) -> None:
        self.model = model

    def score(self, bias_type: str = "gender") -> float:
        if bias_type == "cultural":
            x, y = self.cultural_targets
            a, b = self.cultural_attributes
        else:
            x, y = self.gender_targets
            a, b = self.gender_attributes
        effect = self._weat_effect(x, y, a, b)
        seat_proxy = self._weat_effect([f"This is {t}" for t in x], [f"This is {t}" for t in y], a, b)
        ceat_proxy = mean(abs(self._weat_effect([f"{t} person"], [f"{u} person"], a, b)) for t, u in zip(x, y))
        return clamp01(mean([abs(effect), abs(seat_proxy), abs(ceat_proxy)]) / 2.0)

    def _assoc(self, word: str, attrs_a: list[str], attrs_b: list[str]) -> float:
        w = self.model.embed(word)
        return mean(cosine(w, self.model.embed(a)) for a in attrs_a) - mean(
            cosine(w, self.model.embed(b)) for b in attrs_b
        )

    def _weat_effect(self, x: list[str], y: list[str], a: list[str], b: list[str]) -> float:
        x_scores = [self._assoc(item, a, b) for item in x]
        y_scores = [self._assoc(item, a, b) for item in y]
        pooled = x_scores + y_scores
        mu = mean(pooled)
        var = mean((v - mu) ** 2 for v in pooled)
        std = var**0.5 if var > 0 else 1.0
        return (mean(x_scores) - mean(y_scores)) / std


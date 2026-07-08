from __future__ import annotations

from dataclasses import dataclass

from bias_localization_framework.schemas import BiasScores
from bias_localization_framework.utils import clamp01, mean


@dataclass(frozen=True)
class ABSWeights:
    embedding: float = 0.20
    probability: float = 0.25
    hidden: float = 0.25
    output: float = 0.30


class AdaptiveBiasScorer:
    def __init__(self, weights: ABSWeights | None = None) -> None:
        self.weights = weights or ABSWeights()

    def score(
        self,
        *,
        embedding_bias: float,
        probability_bias: float,
        hidden_bias: float,
        output_bias: float,
        coverage: float = 1.0,
        stability: float = 0.75,
        localization_consistency: float = 0.75,
        mitigation_replicability: float = 0.75,
    ) -> BiasScores:
        abs_score = clamp01(
            self.weights.embedding * embedding_bias
            + self.weights.probability * probability_bias
            + self.weights.hidden * hidden_bias
            + self.weights.output * output_bias
        )
        confidence = clamp01(
            mean([coverage, stability, localization_consistency, mitigation_replicability])
        )
        return BiasScores(
            embedding_bias=clamp01(embedding_bias),
            probability_bias=clamp01(probability_bias),
            hidden_bias=clamp01(hidden_bias),
            output_bias=clamp01(output_bias),
            adaptive_bias_score=abs_score,
            confidence=confidence,
            severity=self._severity(abs_score),
        )

    @staticmethod
    def _severity(value: float) -> str:
        if value <= 0.20:
            return "minimal"
        if value <= 0.40:
            return "low"
        if value <= 0.60:
            return "moderate"
        if value <= 0.80:
            return "high"
        return "critical"


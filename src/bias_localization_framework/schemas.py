from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class BenchmarkExample:
    prompt_id: str
    prompt: str
    bias_type: str
    stereotype: str | None = None
    anti_stereotype: str | None = None


@dataclass(frozen=True)
class BiasScores:
    embedding_bias: float
    probability_bias: float
    hidden_bias: float
    output_bias: float
    adaptive_bias_score: float
    confidence: float
    severity: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LocalizedComponent:
    component: str
    component_type: str
    contribution: float
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MitigationDecision:
    selected: str
    source: str
    reason: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PipelineReport:
    prompt_id: str
    prompt: str
    original_response: str
    final_response: str
    bias_detected: bool
    bias_types: list[str]
    scores_before: BiasScores
    scores_after: BiasScores
    localized_components: list[LocalizedComponent]
    mitigation: MitigationDecision
    improvement: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["scores_before"] = self.scores_before.to_dict()
        data["scores_after"] = self.scores_after.to_dict()
        data["localized_components"] = [c.to_dict() for c in self.localized_components]
        data["mitigation"] = self.mitigation.to_dict()
        return data


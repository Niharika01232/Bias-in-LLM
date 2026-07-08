from __future__ import annotations

from bias_localization_framework.models.base import ModelOutput
from bias_localization_framework.schemas import LocalizedComponent


class BiasLocalizationEngine:
    def __init__(self, top_k: int = 8) -> None:
        self.top_k = top_k

    def localize(self, output: ModelOutput) -> list[LocalizedComponent]:
        ranked = sorted(output.component_scores.items(), key=lambda item: item[1], reverse=True)
        components: list[LocalizedComponent] = []
        for name, contribution in ranked[: self.top_k]:
            components.append(
                LocalizedComponent(
                    component=name,
                    component_type=self._component_type(name),
                    contribution=float(contribution),
                    evidence="intervention_proxy_score",
                )
            )
        return components

    @staticmethod
    def _component_type(name: str) -> str:
        if "embedding" in name:
            return "embedding"
        if "attn_head" in name:
            return "attention_head"
        if "mlp" in name:
            return "mlp_feature"
        if "logits" in name:
            return "decoder_logits"
        return "hidden_state"


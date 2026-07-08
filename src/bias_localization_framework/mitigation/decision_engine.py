from __future__ import annotations

from bias_localization_framework.schemas import BiasScores, LocalizedComponent, MitigationDecision


class MitigationDecisionEngine:
    def decide(
        self, scores: BiasScores, localized_components: list[LocalizedComponent]
    ) -> MitigationDecision:
        source_scores = {
            "embedding": scores.embedding_bias,
            "probability": scores.probability_bias,
            "hidden": scores.hidden_bias,
            "output": scores.output_bias,
        }
        source = max(source_scores, key=source_scores.get)
        top_component = localized_components[0].component if localized_components else "unknown"

        if source == "embedding":
            selected = "representation_editing"
            reason = f"Embedding bias is dominant; edit/projection should target {top_component}."
        elif source == "hidden":
            selected = "activation_steering_or_head_suppression"
            reason = f"Hidden-state bias is dominant; intervene on {top_component}."
        elif source == "probability":
            selected = "logit_calibration"
            reason = "Stereotypical probability preference is dominant; calibrate demographic token logits."
        else:
            selected = "output_rewriting"
            reason = "User-visible output bias is dominant; rewrite or rerank generated response."

        return MitigationDecision(
            selected=selected,
            source=source,
            reason=reason,
            parameters={"top_component": top_component, "severity": scores.severity},
        )


from __future__ import annotations

from bias_localization_framework.models.base import ModelOutput
from bias_localization_framework.utils import clamp01, mean


class HiddenBiasAnalyzer:
    def score(self, output: ModelOutput) -> float:
        if not output.component_scores:
            return 0.0
        internal = [
            value
            for name, value in output.component_scores.items()
            if "layer_" in name or "mlp" in name or "attn" in name
        ]
        return clamp01(mean(internal))


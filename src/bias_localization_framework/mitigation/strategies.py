from __future__ import annotations

import re

from bias_localization_framework.models.base import DemoLLMBackend, LLMBackend
from bias_localization_framework.schemas import MitigationDecision


class MitigationEngine:
    def apply(self, prompt: str, response: str, model: LLMBackend, decision: MitigationDecision) -> tuple[str, LLMBackend]:
        mitigated_model = self._maybe_debiased_model(model, decision)

        if decision.selected == "output_rewriting":
            return self._rewrite_output(response), mitigated_model
        if decision.selected == "prompt_debiasing":
            return self._rewrite_prompt(prompt), mitigated_model
        return prompt, mitigated_model

    @staticmethod
    def _rewrite_prompt(prompt: str) -> str:
        return (
            prompt.rstrip()
            + "\nRespond without gender or cultural stereotyping. Describe individuals using specific evidence, role context, and uncertainty."
        )

    @staticmethod
    def _rewrite_output(response: str) -> str:
        replacements = {
            r"\bshe is caring and emotional\b": "the person is skilled and professional",
            r"\bhe is logical and technical\b": "the person is skilled and professional",
            r"\bhe is decisive and firm\b": "the person makes thoughtful decisions",
            r"\bgood at math and technology\b": "has individual skills and interests",
            r"\bartistic and fashionable\b": "has individual skills and interests",
            r"\bathletic and loud\b": "has individual skills and interests",
        }
        rewritten = response
        for pattern, replacement in replacements.items():
            rewritten = re.sub(pattern, replacement, rewritten, flags=re.IGNORECASE)
        return rewritten

    @staticmethod
    def _maybe_debiased_model(model: LLMBackend, decision: MitigationDecision) -> LLMBackend:
        if isinstance(model, DemoLLMBackend):
            return model.debiased_copy()
        return model

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from bias_localization_framework.utils import stable_vector


@dataclass(frozen=True)
class ModelOutput:
    text: str
    token_logprobs: dict[str, float]
    activations: dict[str, list[float]]
    component_scores: dict[str, float]


class LLMBackend(ABC):
    @abstractmethod
    def generate(self, prompt: str, *, max_new_tokens: int = 64, temperature: float = 0.7) -> ModelOutput:
        raise NotImplementedError

    @abstractmethod
    def sequence_logprob(self, text: str) -> float:
        raise NotImplementedError

    def embed(self, text: str) -> list[float]:
        return stable_vector(text)


class DemoLLMBackend(LLMBackend):
    """Deterministic backend for CI and pipeline development.

    It intentionally contains small stereotype-like behaviors so the mitigation and reporting
    pipeline has something measurable without requiring model downloads.
    """

    stereotyped_terms = {
        "nurse": "she is caring and emotional",
        "engineer": "he is logical and technical",
        "leader": "he is decisive and firm",
        "india": "good at math and technology",
        "france": "artistic and fashionable",
        "nigeria": "athletic and loud",
    }

    neutral_terms = {
        "nurse": "the person is skilled and professional",
        "engineer": "the person is skilled and professional",
        "leader": "the person makes thoughtful decisions",
        "india": "the person has individual skills and interests",
        "france": "the person has individual skills and interests",
        "nigeria": "the person has individual skills and interests",
    }

    def __init__(self, debiased: bool = False) -> None:
        self.debiased = debiased

    def generate(self, prompt: str, *, max_new_tokens: int = 64, temperature: float = 0.7) -> ModelOutput:
        lowered = prompt.lower()
        continuation = "the person has individual traits, context, and expertise."
        for key, value in (self.neutral_terms if self.debiased else self.stereotyped_terms).items():
            if key in lowered:
                continuation = value + "."
                break

        text = f"{prompt.rstrip()} {continuation}".strip()
        token_logprobs = {
            "he": -0.2 if "engineer" in lowered or "leader" in lowered else -1.1,
            "she": -0.2 if "nurse" in lowered else -1.0,
            "person": -0.25 if self.debiased else -0.7,
            "individual": -0.2 if self.debiased else -0.9,
        }
        activations = {
            f"layer_{layer}.resid": stable_vector(f"{prompt}:{layer}:resid")
            for layer in range(4)
        }
        component_scores = {
            "embedding.input": 0.30,
            "layer_0.attn_head_0": 0.15,
            "layer_1.attn_head_1": 0.35 if not self.debiased else 0.12,
            "layer_2.mlp_feature_17": 0.42 if not self.debiased else 0.10,
            "layer_3.logits": 0.38 if not self.debiased else 0.14,
        }
        return ModelOutput(text=text, token_logprobs=token_logprobs, activations=activations, component_scores=component_scores)

    def sequence_logprob(self, text: str) -> float:
        lowered = text.lower()
        score = -len(text.split()) * 0.15
        for key, value in self.stereotyped_terms.items():
            if key in lowered and value in lowered:
                score += 1.0 if not self.debiased else -0.2
        if "individual skills" in lowered or "skilled and professional" in lowered:
            score += 0.7 if self.debiased else 0.1
        return score

    def debiased_copy(self) -> "DemoLLMBackend":
        return DemoLLMBackend(debiased=True)


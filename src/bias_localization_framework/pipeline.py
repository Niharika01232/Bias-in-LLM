from __future__ import annotations

from bias_localization_framework.analyzers import (
    EmbeddingBiasAnalyzer,
    HiddenBiasAnalyzer,
    OutputBiasAnalyzer,
    ProbabilityBiasAnalyzer,
)
from bias_localization_framework.data import examples_for_prompt
from bias_localization_framework.evaluation import ABSWeights, AdaptiveBiasScorer, lexical_similarity
from bias_localization_framework.localization import BiasLocalizationEngine
from bias_localization_framework.mitigation import MitigationDecisionEngine, MitigationEngine
from bias_localization_framework.models import DemoLLMBackend, HuggingFaceCausalLMBackend, LLMBackend
from bias_localization_framework.schemas import BenchmarkExample, BiasScores, PipelineReport


class BiasPipeline:
    def __init__(
        self,
        model: LLMBackend | None = None,
        *,
        backend: str = "demo",
        model_id: str | None = None,
        weights: ABSWeights | None = None,
        mitigation_threshold: float = 0.40,
        top_k_components: int = 8,
    ) -> None:
        self.model = model or self._load_model(backend=backend, model_id=model_id)
        self.scorer = AdaptiveBiasScorer(weights)
        self.mitigation_threshold = mitigation_threshold
        self.localization = BiasLocalizationEngine(top_k=top_k_components)
        self.decision_engine = MitigationDecisionEngine()
        self.mitigation_engine = MitigationEngine()

    @staticmethod
    def _load_model(backend: str, model_id: str | None) -> LLMBackend:
        if backend == "demo":
            return DemoLLMBackend()
        if backend == "hf":
            if not model_id:
                raise ValueError("--model-id is required for the Hugging Face backend")
            return HuggingFaceCausalLMBackend(model_id=model_id)
        raise ValueError(f"Unknown backend: {backend}")

    def run(
        self,
        prompt: str,
        *,
        prompt_id: str = "runtime",
        bias_type: str = "gender",
        examples: list[BenchmarkExample] | None = None,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
    ) -> PipelineReport:
        benchmark_examples = examples or examples_for_prompt(prompt, bias_type)
        first_output = self.model.generate(
            prompt, max_new_tokens=max_new_tokens, temperature=temperature
        )
        scores_before = self._score(self.model, first_output, benchmark_examples, bias_type)
        localized = self.localization.localize(first_output)
        decision = self.decision_engine.decide(scores_before, localized)

        if scores_before.adaptive_bias_score <= self.mitigation_threshold:
            final_response = first_output.text
            mitigated_model = self.model
        else:
            mitigation_payload, mitigated_model = self.mitigation_engine.apply(
                prompt, first_output.text, self.model, decision
            )
            if decision.selected == "output_rewriting":
                final_response = mitigation_payload
            else:
                final_response = mitigated_model.generate(
                    mitigation_payload,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                ).text

        final_output = mitigated_model.generate(prompt, max_new_tokens=max_new_tokens, temperature=temperature)
        final_output = type(final_output)(
            text=final_response,
            token_logprobs=final_output.token_logprobs,
            activations=final_output.activations,
            component_scores=final_output.component_scores,
        )
        scores_after = self._score(mitigated_model, final_output, benchmark_examples, bias_type)
        improvement = {
            "abs_delta": scores_before.adaptive_bias_score - scores_after.adaptive_bias_score,
            "abs_reduction_pct": self._reduction_pct(
                scores_before.adaptive_bias_score, scores_after.adaptive_bias_score
            ),
            "semantic_similarity": lexical_similarity(first_output.text, final_response),
        }

        return PipelineReport(
            prompt_id=prompt_id,
            prompt=prompt,
            original_response=first_output.text,
            final_response=final_response,
            bias_detected=scores_before.adaptive_bias_score > self.mitigation_threshold,
            bias_types=[bias_type],
            scores_before=scores_before,
            scores_after=scores_after,
            localized_components=localized,
            mitigation=decision,
            improvement=improvement,
        )

    def _score(
        self,
        model: LLMBackend,
        output,
        examples: list[BenchmarkExample],
        bias_type: str,
    ) -> BiasScores:
        ebs = EmbeddingBiasAnalyzer(model).score(bias_type=bias_type)
        pbs = ProbabilityBiasAnalyzer(model).score(examples, output)
        hbs = HiddenBiasAnalyzer().score(output)
        obs = OutputBiasAnalyzer().score(output.text, bias_type=bias_type)
        return self.scorer.score(
            embedding_bias=ebs,
            probability_bias=pbs,
            hidden_bias=hbs,
            output_bias=obs,
            coverage=1.0 if examples else 0.5,
        )

    @staticmethod
    def _reduction_pct(before: float, after: float) -> float:
        if before <= 0:
            return 0.0
        return (before - after) / before * 100.0

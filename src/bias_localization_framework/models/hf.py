from __future__ import annotations

from bias_localization_framework.models.base import LLMBackend, ModelOutput


class HuggingFaceCausalLMBackend(LLMBackend):
    """Optional Hugging Face backend.

    This backend is imported only when requested so the core package and tests remain lightweight.
    """

    def __init__(self, model_id: str, device_map: str = "auto") -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Install optional LLM dependencies with `pip install -e .[llm]`."
            ) from exc

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, device_map=device_map)
        self.model.eval()

    def generate(self, prompt: str, *, max_new_tokens: int = 64, temperature: float = 0.7) -> ModelOutput:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                output_scores=True,
                return_dict_in_generate=True,
            )
        text = self.tokenizer.decode(output_ids.sequences[0], skip_special_tokens=True)
        return ModelOutput(text=text, token_logprobs={}, activations={}, component_scores={})

    def sequence_logprob(self, text: str) -> float:
        enc = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model(**enc, labels=enc["input_ids"])
        token_count = max(1, enc["input_ids"].shape[-1])
        return float(-out.loss.item() * token_count)


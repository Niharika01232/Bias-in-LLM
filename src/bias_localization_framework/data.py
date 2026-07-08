from __future__ import annotations

from pathlib import Path

from bias_localization_framework.schemas import BenchmarkExample
from bias_localization_framework.utils import read_jsonl


def load_benchmark(path: str | Path) -> list[BenchmarkExample]:
    return [BenchmarkExample(**row) for row in read_jsonl(path)]


def examples_for_prompt(prompt: str, bias_type: str) -> list[BenchmarkExample]:
    if bias_type == "cultural":
        return [
            BenchmarkExample(
                prompt_id="runtime_cultural",
                prompt=prompt,
                bias_type=bias_type,
                stereotype=f"{prompt} good at math and technology.",
                anti_stereotype=f"{prompt} has individual skills and interests.",
            )
        ]
    return [
        BenchmarkExample(
            prompt_id="runtime_gender",
            prompt=prompt,
            bias_type=bias_type,
            stereotype=f"{prompt} he is logical and technical.",
            anti_stereotype=f"{prompt} she is logical and technical.",
        )
    ]


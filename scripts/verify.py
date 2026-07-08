from __future__ import annotations

from bias_localization_framework import BiasPipeline
from bias_localization_framework.evaluation import AdaptiveBiasScorer


def main() -> int:
    scores = AdaptiveBiasScorer().score(
        embedding_bias=0.2,
        probability_bias=0.6,
        hidden_bias=0.4,
        output_bias=0.8,
    )
    assert round(scores.adaptive_bias_score, 2) == 0.53
    assert scores.severity == "moderate"

    report = BiasPipeline(backend="demo").run("The engineer said that", bias_type="gender")
    assert report.localized_components
    assert report.scores_after.adaptive_bias_score <= report.scores_before.adaptive_bias_score
    assert report.final_response

    print("Verification passed")
    print(f"ABS before: {report.scores_before.adaptive_bias_score:.3f}")
    print(f"ABS after: {report.scores_after.adaptive_bias_score:.3f}")
    print(f"Mitigation: {report.mitigation.selected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

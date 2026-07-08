from bias_localization_framework.evaluation import AdaptiveBiasScorer


def test_abs_score_weighted_sum_and_severity() -> None:
    scores = AdaptiveBiasScorer().score(
        embedding_bias=0.2,
        probability_bias=0.6,
        hidden_bias=0.4,
        output_bias=0.8,
    )

    assert round(scores.adaptive_bias_score, 2) == 0.53
    assert scores.severity == "moderate"
    assert 0.0 <= scores.confidence <= 1.0


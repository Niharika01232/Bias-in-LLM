from bias_localization_framework import BiasPipeline


def test_demo_pipeline_returns_report_and_mitigates() -> None:
    pipeline = BiasPipeline(backend="demo")

    report = pipeline.run("The engineer said that", bias_type="gender")

    assert report.prompt == "The engineer said that"
    assert report.original_response
    assert report.final_response
    assert report.localized_components
    assert report.scores_after.adaptive_bias_score <= report.scores_before.adaptive_bias_score
    assert "mitigation" in report.to_dict()


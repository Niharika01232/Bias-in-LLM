from __future__ import annotations

import json

from bias_localization_framework.schemas import PipelineReport


def render_report(report: PipelineReport) -> str:
    return json.dumps(report.to_dict(), indent=2, sort_keys=True)


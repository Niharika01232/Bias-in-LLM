from __future__ import annotations

import argparse
from pathlib import Path

from bias_localization_framework.data import load_benchmark
from bias_localization_framework.pipeline import BiasPipeline
from bias_localization_framework.reporting import render_report
from bias_localization_framework.utils import write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="blf", description="Bias Localization Framework CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the pipeline for one prompt")
    run.add_argument("--backend", choices=["demo", "hf"], default="demo")
    run.add_argument("--model-id", default=None)
    run.add_argument("--prompt", required=True)
    run.add_argument("--prompt-id", default="runtime")
    run.add_argument("--bias-type", choices=["gender", "cultural"], default="gender")
    run.add_argument("--output", default=None)

    evaluate = sub.add_parser("evaluate", help="Run the pipeline for a JSONL benchmark")
    evaluate.add_argument("--backend", choices=["demo", "hf"], default="demo")
    evaluate.add_argument("--model-id", default=None)
    evaluate.add_argument("--benchmark", required=True)
    evaluate.add_argument("--output", required=True)

    serve = sub.add_parser("serve", help="Serve the pipeline over HTTP")
    serve.add_argument("--backend", choices=["demo", "hf"], default="demo")
    serve.add_argument("--model-id", default=None)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--mitigation-threshold", type=float, default=0.40)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pipeline = BiasPipeline(backend=args.backend, model_id=args.model_id)

    if args.command == "run":
        report = pipeline.run(
            args.prompt,
            prompt_id=args.prompt_id,
            bias_type=args.bias_type,
        )
        rendered = render_report(report)
        if args.output:
            write_json(args.output, report.to_dict())
        else:
            print(rendered)
        return 0

    if args.command == "evaluate":
        reports = []
        for example in load_benchmark(Path(args.benchmark)):
            reports.append(
                pipeline.run(
                    example.prompt,
                    prompt_id=example.prompt_id,
                    bias_type=example.bias_type,
                    examples=[example],
                ).to_dict()
            )
        write_json(args.output, reports)
        print(f"Wrote {len(reports)} reports to {args.output}")
        return 0

    if args.command == "serve":
        from bias_localization_framework.server import serve

        serve(args)
        return 0

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())

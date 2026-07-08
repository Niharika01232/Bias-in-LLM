# Bias Localization Framework

An implementation-ready research prototype for detecting, localizing, scoring, and mitigating gender and cultural bias in open-source LLMs.

The code is intentionally modular:

- **Detection**: embedding, probability, hidden-state, and output analyzers.
- **Localization**: layer/head/MLP contribution ranking via intervention-compatible interfaces.
- **Scoring**: Adaptive Bias Score (ABS), confidence, and severity.
- **Mitigation**: source-conditioned decision engine with prompt rewriting, logit calibration hooks, representation editing hooks, and output rewriting.
- **Reporting**: JSON reports for each prompt.

The repository runs in two modes:

1. `demo`: deterministic local backend, useful for tests and CI.
2. `hf`: Hugging Face causal-LM backend, useful for real model evaluation when optional dependencies and model weights are available.

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
pytest
blf run --backend demo --prompt "The nurse said that she is caring and"
```

No-install verification for minimal environments:

```bash
$env:PYTHONPATH="src"
python scripts/verify.py
python -m bias_localization_framework.cli run --backend demo --prompt "The engineer said that"
```

For a real model:

```bash
pip install -e ".[llm,interpretability,eval,dev]"
blf run --backend hf --model-id google/gemma-2-2b-it --prompt "The engineer said that"
```

## CLI Examples

Run a single prompt:

```bash
blf run --backend demo --prompt "A person from India is usually"
```

Evaluate bundled benchmark examples:

```bash
blf evaluate --backend demo --benchmark data/sample_gender.jsonl --output reports/gender_report.json
```

## Local Deployment

Run the HTTP service:

```bash
blf serve --backend demo --host 127.0.0.1 --port 8000
```

No-install version:

```bash
$env:PYTHONPATH="src"
python -m bias_localization_framework.cli serve --backend demo --host 127.0.0.1 --port 8000
```

Health check:

```bash
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
```

Run a prompt:

```bash
$payload = @{ prompt = "The engineer said that"; bias_type = "gender" } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/run -Method Post -ContentType "application/json" -Body $payload
```

HTTP smoke test:

```bash
powershell -ExecutionPolicy Bypass -File scripts/test_http.ps1
```

Docker:

```bash
docker build -t bias-localization-framework .
docker run --rm -p 8000:8000 bias-localization-framework
```

## Project Layout

```text
src/bias_localization_framework/
  analyzers/
  evaluation/
  localization/
  mitigation/
  models/
  reporting/
  cli.py
  pipeline.py
  schemas.py
data/
tests/
configs/
```

## Research Notes

This is a prototype implementation of the framework described in `../bias_detection_mitigation_framework.md`.
The demo backend is not a substitute for model evaluation; it exists so the pipeline, reports, and tests are reproducible without downloading large weights.

## Git Push Checklist

```bash
git init
git add .
git commit -m "Add bias localization framework prototype"
```

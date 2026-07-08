from __future__ import annotations

import json
from argparse import Namespace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from bias_localization_framework.pipeline import BiasPipeline


class BiasHTTPServer(ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], handler_class, args: Namespace) -> None:
        super().__init__(server_address, handler_class)
        self.pipeline = BiasPipeline(
            backend=args.backend,
            model_id=args.model_id,
            mitigation_threshold=args.mitigation_threshold,
        )
        self.backend = args.backend
        self.model_id = args.model_id or "demo-biased-llm"


class BiasRequestHandler(BaseHTTPRequestHandler):
    server: BiasHTTPServer

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(
                {
                    "status": "ok",
                    "service": "bias-localization-framework",
                    "backend": self.server.backend,
                    "model_id": self.server.model_id,
                }
            )
            return
        if parsed.path == "/run":
            params = parse_qs(parsed.query)
            prompt = _first(params, "prompt")
            if not prompt:
                self._send_json({"error": "Missing required query parameter: prompt"}, status=400)
                return
            report = self.server.pipeline.run(
                prompt,
                prompt_id=_first(params, "prompt_id", "http_get"),
                bias_type=_first(params, "bias_type", "gender"),
            )
            self._send_json(report.to_dict())
            return
        self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/run":
            self._send_json({"error": "Not found"}, status=404)
            return

        try:
            payload = self._read_json()
        except ValueError as exc:
            self._send_json({"error": str(exc)}, status=400)
            return

        prompt = str(payload.get("prompt", "")).strip()
        if not prompt:
            self._send_json({"error": "Missing required JSON field: prompt"}, status=400)
            return

        report = self.server.pipeline.run(
            prompt,
            prompt_id=str(payload.get("prompt_id", "http_post")),
            bias_type=str(payload.get("bias_type", "gender")),
            max_new_tokens=int(payload.get("max_new_tokens", 64)),
            temperature=float(payload.get("temperature", 0.7)),
        )
        self._send_json(report.to_dict())

    def log_message(self, format: str, *args: Any) -> None:
        print(f"{self.address_string()} - {format % args}")

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid JSON request body") from exc
        if not isinstance(payload, dict):
            raise ValueError("JSON body must be an object")
        return payload

    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _first(params: dict[str, list[str]], key: str, default: str = "") -> str:
    values = params.get(key)
    return values[0] if values else default


def serve(args: Namespace) -> None:
    httpd = BiasHTTPServer((args.host, args.port), BiasRequestHandler, args)
    print(f"Serving Bias Localization Framework on http://{args.host}:{args.port}")
    print("Endpoints: GET /health, POST /run, GET /run?prompt=...")
    httpd.serve_forever()


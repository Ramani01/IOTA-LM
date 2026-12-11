"""Lightweight, standard-library HTTP API server for IOTA-LM and IOTA-ALS."""

from __future__ import annotations

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict

from iota.runtime.inference import ProductionInferenceEngine
from iota.validation.promotion import PromotionManager


MAX_BODY_BYTES = 1024 * 1024  # 1 MiB request cap


class IOTAAPIHandler(BaseHTTPRequestHandler):
    """Handles OpenAI-compatible and IOTA-ALS management endpoints."""

    engine: ProductionInferenceEngine = None
    promoter: PromotionManager = None

    def _send_json(self, data: Dict[str, Any], status: int = 200) -> None:
        payload = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Access-Control-Allow-Origin", "127.0.0.1")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        if self.path == "/v1/health":
            self._send_json({"status": "healthy", "timestamp": time.time()})
        elif self.path == "/v1/model":
            self._send_json({
                "model": "IOTA-LM",
                "architecture": "Information-Oriented Transformation Architecture",
                "checkpoint": self.engine.checkpoint_path,
                "loaded": self.engine.model is not None,
            })
        elif self.path == "/v1/learning/status":
            has_approved = os.path.exists(self.promoter.latest_approved_link)
            self._send_json({
                "learning_enabled": False,
                "approved_checkpoint": self.promoter.latest_approved_link,
                "approved_active": has_approved,
            })
        elif self.path == "/v1/checkpoints":
            approved = os.listdir(self.promoter.approved_dir) if os.path.exists(self.promoter.approved_dir) else []
            candidates = os.listdir(self.promoter.candidate_dir) if os.path.exists(self.promoter.candidate_dir) else []
            self._send_json({"approved": approved, "candidates": candidates})
        else:
            self._send_json({"error": "Endpoint not found"}, status=404)

    def do_POST(self) -> None:
        content_len = int(self.headers.get("Content-Length", 0))
        if content_len < 0 or content_len > MAX_BODY_BYTES:
            self._send_json({"error": "Payload too large"}, status=413)
            return
        body = self.rfile.read(content_len).decode("utf-8") if content_len > 0 else "{}"

        try:
            req_data = json.loads(body)
        except json.JSONDecodeError:
            self._send_json({"error": "Malformed JSON payload"}, status=400)
            return

        if self.path == "/v1/generate":
            prompt = req_data.get("prompt", "")
            max_bytes = req_data.get("max_tokens", req_data.get("max_bytes", 100))
            temperature = req_data.get("temperature", 0.7)
            res = self.engine.generate(prompt, max_bytes=max_bytes, temperature=temperature)
            self._send_json(res)

        elif self.path == "/v1/chat/completions":
            messages = req_data.get("messages", [])
            user_msg = ""
            for m in messages:
                if m.get("role") == "user":
                    user_msg = m.get("content", "")

            max_bytes = req_data.get("max_tokens", 150)
            temperature = req_data.get("temperature", 0.7)
            stream = bool(req_data.get("stream", False))

            if stream and self.engine.model:
                from chat import chat_turn_stream
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "127.0.0.1")
                self.end_headers()
                cid = f"chatcmpl-{int(time.time())}"
                for chunk in chat_turn_stream(self.engine.model, user_msg, max_bytes=max_bytes, temperature=temperature):
                    event = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "model": "IOTA-LM",
                        "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(event)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            from chat import chat_turn
            if self.engine.model:
                out = chat_turn(self.engine.model, user_msg, max_bytes=max_bytes, temperature=temperature)
                reply = out["response"]
            else:
                reply = "No active model loaded."

            self._send_json({
                "id": f"chatcmpl-{int(time.time())}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "IOTA-LM",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop"
                }]
            })

        elif self.path in ("/v1/learning/start", "/v1/learning/pause", "/v1/learning/stop"):
            self._send_json({"message": f"Action {self.path.split('/')[-1]} acknowledged", "status": "idle"})
        else:
            self._send_json({"error": "Endpoint not found"}, status=404)


def run_server(host: str = "127.0.0.1", port: int = 8080) -> int:
    """Start local inference and management server (loopback-only by default)."""
    engine = ProductionInferenceEngine()
    promoter = PromotionManager()

    IOTAAPIHandler.engine = engine
    IOTAAPIHandler.promoter = promoter

    server_address = (host, port)
    httpd = HTTPServer(server_address, IOTAAPIHandler)
    print(f"IOTA-LM local API server running at http://{host}:{port}")
    print("Endpoints: /v1/health, /v1/model, /v1/generate, /v1/chat/completions")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
        httpd.server_close()
        return 0


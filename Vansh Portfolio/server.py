"""
Lightweight HTTP server for Vansh Berwal's ML Portfolio.
Serves static files and provides live Python API endpoints for:
- GET  /api/model      -> current trained OLS artifacts
- POST /api/predict    -> run live prediction via Python OLS weights
- POST /api/retrain    -> retrain OLS model with optional custom train split
- POST /api/contact    -> validate and store portfolio contact inquiries locally
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
ML_DIR = ROOT_DIR / "ml_sales_prediction"
sys.path.insert(0, str(ML_DIR))

from predict import load_artifacts, predict_sales  # noqa: E402
from train_model import train_and_export  # noqa: E402

INQUIRIES_FILE = ROOT_DIR / "inquiries.jsonl"


class PortfolioHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT_DIR), **kwargs)

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        if self.path == "/api/model":
            try:
                self._send_json(HTTPStatus.OK, load_artifacts())
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return
        if self.path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok", "author": "Vansh Berwal"})
            return
        super().do_GET()

    def do_POST(self) -> None:
        try:
            body = self._read_json_body()
        except json.JSONDecodeError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON payload"})
            return

        if self.path == "/api/predict":
            try:
                result = predict_sales(
                    month_index=int(body.get("month_index", 61)),
                    tv_ad_spend_k=float(body.get("tv_ad_spend_k", 32.0)),
                    digital_ad_spend_k=float(body.get("digital_ad_spend_k", 31.0)),
                    discount_pct=float(body.get("discount_pct", 10.0)),
                    seasonality_index=float(body.get("seasonality_index", 1.05)),
                )
                self._send_json(HTTPStatus.OK, result)
            except (TypeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        if self.path == "/api/retrain":
            results = train_and_export(save_csv=True)
            self._send_json(HTTPStatus.OK, results)
            return

        if self.path == "/api/contact":
            name = str(body.get("name", "")).strip()
            email = str(body.get("email", "")).strip()
            message = str(body.get("message", "")).strip()
            if not name or not email or not message or "@" not in email:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "Please provide a valid name, email, and message."},
                )
                return
            entry = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "name": name,
                "email": email,
                "message": message,
            }
            with INQUIRIES_FILE.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "message": "Inquiry received and saved! You can also open Gmail or mailto directly.",
                },
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown API endpoint"})


def run(port: int = 8000) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), PortfolioHandler)
    print(f"Vansh Berwal Portfolio running at http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        server.server_close()


if __name__ == "__main__":
    port_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    run(port=port_arg)

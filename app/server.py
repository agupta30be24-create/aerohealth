"""AeroHealth 3D website server: serves web/ and runs the trained FD001 model on uploaded files.

Run from the repo root:   python app/server.py     -> http://localhost:8765   (--port to change)

  GET  /                    landing page (web/index.html)
  GET  /monitor.html        3D fleet monitor
  GET  /examples/<name>     the example upload file
  POST /api/predict         body = engine sensor file -> predictions, risk and SHAP as JSON

Uploads use the same code as the NASA test fleet (src/export_frontend.build_payload): training scaler -> trained
XGBoost -> calibrated risk -> SHAP. Nothing is fitted on uploaded data. Standard library only, localhost only.
"""
import argparse
import json
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import aerohealth as ah  # noqa: E402
import export_frontend as ef  # noqa: E402

MAX_UPLOAD = 50 * 1024 * 1024
EXAMPLES = {p.name: p for p in (ROOT / "examples").glob("*.csv")}
_model, _lock = None, threading.Lock()


def trained():
    global _model
    with _lock:
        if _model is None:
            print("training the FD001 model (first upload only)...", flush=True)
            _model = ef.TrainedModel()
        return _model


class Handler(SimpleHTTPRequestHandler):
    def _json(self, code, obj):
        body = json.dumps(obj, separators=(",", ":")).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            return self._json(200, {"ok": True})
        if path.startswith("/examples/"):
            p = EXAMPLES.get(path.split("/")[-1])
            if not p:
                return self._json(404, {"error": "No such example."})
            data = p.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/csv")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        return super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path != "/api/predict":
            return self._json(404, {"error": "Not found."})
        size = int(self.headers.get("Content-Length") or 0)
        if size <= 0:
            return self._json(400, {"error": "The file is empty."})
        if size > MAX_UPLOAD:
            return self._json(413, {"error": "File too large (limit 50 MB)."})
        data = self.rfile.read(size)
        try:
            return self._json(200, ef.upload_payload(trained(), ah.read_engine_file(data)))
        except ah.UploadError as e:
            return self._json(400, {"error": str(e)})
        except Exception as e:  # unexpected: report, do not crash the server
            return self._json(500, {"error": f"Could not analyse this file ({type(e).__name__}: {e})."})

    def log_message(self, fmt, *args):
        if "/api/" in str(args[0] if args else ""):
            super().log_message(fmt, *args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 only if others on your network should reach it")
    a = ap.parse_args()
    server = ThreadingHTTPServer((a.host, a.port), partial(Handler, directory=str(ROOT / "web")))
    print(f"AeroHealth 3D: http://localhost:{a.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

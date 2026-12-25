"""Local dependency-free HTTP server for the explicitly labelled preview engine."""
from __future__ import annotations

import json
import mimetypes
import traceback
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .service import MAX_UPLOAD, ROOT, PredictionService


def create_server(service: PredictionService, host: str = "127.0.0.1", port: int = 8000):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ApexPredict/1.0"

        def send_content(self, status: int, content: bytes, content_type: str, download: bool = False):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-cache")
            if download:
                self.send_header("Content-Disposition", 'attachment; filename="apexpredict-races.csv"')
            self.end_headers()
            self.wfile.write(content)

        def json(self, status: int, value):
            self.send_content(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/api/health":
                return self.json(200, {"status": "ok", "engine": "heuristic" if service.preview else "machine_learning"})
            if path == "/api/dashboard":
                return self.json(200, service.dashboard())
            if path == "/api/data/export":
                return self.send_content(200, service.export(), "text/csv; charset=utf-8", download=True)
            assets = {"/": "index.html", "/static/index.html": "index.html", "/static/app.js": "app.js",
                      "/static/style.css": "style.css", "/static/favicon.svg": "favicon.svg"}
            filename = assets.get(path)
            if filename and (ROOT / "static" / filename).is_file():
                content_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
                return self.send_content(200, (ROOT / "static" / filename).read_bytes(), content_type + "; charset=utf-8")
            self.json(404, {"detail": "Page not found."})

        def do_POST(self):
            try:
                path = urlparse(self.path).path
                if path not in ("/api/predict", "/api/model/train", "/api/data/upload"):
                    return self.json(404, {"detail": "Endpoint not found."})
                size = int(self.headers.get("Content-Length", "0"))
                limit = MAX_UPLOAD + 65536 if path == "/api/data/upload" else 65536
                if size < 0 or size > limit:
                    return self.json(413, {"detail": "Request exceeds the upload limit (8 MB for CSV)."})
                body = self.rfile.read(size)
                if path == "/api/model/train":
                    return self.json(200, service.train())
                if path == "/api/predict":
                    payload = json.loads(body)
                    if not isinstance(payload, dict) or not isinstance(payload.get("circuit_id"), str) or not isinstance(payload.get("entries"), list):
                        raise ValueError("Supply circuit_id and an entries array.")
                    return self.json(200, service.predict(payload["entries"], payload["circuit_id"]))
                content_type = self.headers.get("Content-Type", "")
                if not content_type.startswith("multipart/form-data"):
                    raise ValueError("Upload a CSV using multipart field 'file'.")
                message = BytesParser(policy=policy.default).parsebytes(
                    f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode() + body)
                for part in message.iter_parts():
                    if part.get_param("name", header="content-disposition") == "file":
                        content = part.get_payload(decode=True)
                        if not isinstance(content, bytes):
                            raise ValueError("Invalid CSV file attachment.")
                        return self.json(200, service.replace_data(content))
                raise ValueError("CSV upload is missing the 'file' field.")
            except (ValueError, TypeError, KeyError, UnicodeError) as exc:
                self.json(400, {"detail": str(exc)})
            except Exception:
                traceback.print_exc()
                self.json(500, {"detail": "Request failed. See the server terminal for details."})

        def log_message(self, format, *args):
            print(f"[ApexPredict] {self.address_string()} {format % args}")

    return ThreadingHTTPServer((host, port), Handler)


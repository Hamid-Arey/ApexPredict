"""Exercise the preview HTTP contract over loopback using only Python's stdlib."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from apex_predict.demo import generate_demo
from apex_predict.server import create_server
from apex_predict.service import PredictionService


class PreviewHttpTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.data_path = Path(self.directory.name) / "races.csv"
        generate_demo(self.data_path)
        self.service = PredictionService(self.data_path, preview=True)
        try:
            self.server = create_server(self.service, "127.0.0.1", 0)
        except OSError as exc:
            if isinstance(exc, PermissionError) or getattr(exc, "winerror", None) == 10013:
                self.skipTest(f"Loopback socket access is denied by this environment: {exc}")
            raise
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_server)
        self.origin = f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def request(self, path, *, method="GET", body=None, content_type=None):
        headers = {"Content-Type": content_type} if content_type else {}
        request = Request(self.origin + path, data=body, headers=headers, method=method)
        try:
            with urlopen(request, timeout=10) as response:
                return response.status, response.headers, response.read()
        except HTTPError as response:
            with response:
                return response.code, response.headers, response.read()

    def post_json(self, path, payload):
        return self.request(
            path, method="POST", body=json.dumps(payload).encode(), content_type="application/json"
        )

    def upload(self, content, field="file"):
        boundary = "ApexPredictBoundary-HttpTest"
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field}"; filename="results.csv"\r\n'
            "Content-Type: text/csv\r\n\r\n"
        ).encode() + content + f"\r\n--{boundary}--\r\n".encode()
        return self.request(
            "/api/data/upload", method="POST", body=body,
            content_type=f"multipart/form-data; boundary={boundary}",
        )

    def test_health_dashboard_and_forecast(self):
        status, _, body = self.request("/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"status": "ok", "engine": "heuristic"})
        status, _, body = self.request("/api/dashboard")
        self.assertEqual(status, 200)
        dashboard = json.loads(body)
        self.assertEqual(dashboard["dataset"]["races"], 66)
        self.assertEqual(dashboard["dataset"]["kind"], "demo")
        status, _, body = self.post_json(
            "/api/predict",
            {"circuit_id": "monza", "entries": [
                {"driver_id": "max_verstappen", "grid": 1},
                {"driver_id": "norris", "grid": 2},
            ]},
        )
        self.assertEqual(status, 200)
        forecast = json.loads(body)
        self.assertEqual(len(forecast["predictions"]), 2)
        self.assertAlmostEqual(sum(row["win_probability"] for row in forecast["predictions"]), 1)

    def test_serves_html_css_and_javascript(self):
        for path, content_type in [
            ("/", "text/html"),
            ("/static/style.css", "text/css"),
            ("/static/app.js", "javascript"),
        ]:
            with self.subTest(path=path):
                status, headers, body = self.request(path)
                self.assertEqual(status, 200)
                self.assertIn(content_type, headers["Content-Type"])
                self.assertEqual(headers["X-Content-Type-Options"], "nosniff")
                self.assertTrue(body)

    def test_rejects_invalid_json_and_grid(self):
        status, _, body = self.request(
            "/api/predict", method="POST", body=b"{", content_type="application/json"
        )
        self.assertEqual(status, 400)
        self.assertIn("detail", json.loads(body))
        status, _, body = self.post_json(
            "/api/predict",
            {"circuit_id": "monza", "entries": [
                {"driver_id": "max_verstappen", "grid": 1},
                {"driver_id": "norris", "grid": 1},
            ]},
        )
        self.assertEqual(status, 400)
        self.assertIn("detail", json.loads(body))

    def test_rejected_multipart_upload_preserves_active_export(self):
        original = self.data_path.read_bytes()
        status, _, body = self.upload(b"season,round\n2024,1\n")
        self.assertEqual(status, 400)
        self.assertIn("detail", json.loads(body))
        status, _, exported = self.request("/api/data/export")
        self.assertEqual(status, 200)
        self.assertEqual(exported, original)
        status, _, _ = self.upload(original, field="wrong_field")
        self.assertEqual(status, 400)
        self.assertEqual(self.data_path.read_bytes(), original)

    def test_valid_multipart_upload_activates_dataset_and_export(self):
        replacement = self.data_path.read_bytes().replace(b"Max Verstappen", b"HTTP Example Driver")
        status, _, body = self.upload(replacement)
        self.assertEqual(status, 200)
        dashboard = json.loads(body)
        self.assertEqual(dashboard["dataset"]["kind"], "custom")
        self.assertIn("HTTP Example Driver", {row["driver_name"] for row in dashboard["drivers"]})
        status, headers, exported = self.request("/api/data/export")
        self.assertEqual(status, 200)
        self.assertIn("text/csv", headers["Content-Type"])
        self.assertIn("attachment", headers["Content-Disposition"])
        self.assertEqual(exported, replacement)

    def test_retrain_and_missing_routes(self):
        status, _, body = self.post_json("/api/model/train", {})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["model"]["engine"], "heuristic")
        for path in ("/missing", "/static/../README.md"):
            with self.subTest(path=path):
                status, _, body = self.request(path)
                self.assertEqual(status, 404)
                self.assertIn("detail", json.loads(body))


if __name__ == "__main__":
    unittest.main()

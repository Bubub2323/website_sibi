import base64
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

ROOT = Path(__file__).resolve().parent
# Gunakan lingkungan Python yang sudah ada di Mac jika Python default belum siap.
local_python = Path.home() / "machinelearning/.venv/bin/python"
if not find_spec("mediapipe") and local_python.is_file() and Path(sys.executable) != local_python:
    os.execv(str(local_python), [str(local_python), str(Path(__file__).resolve())])

import mediapipe as mp
import numpy as np

PORT = 8766
ORIGINS = {f"http://{host}:{port}" for host in ("127.0.0.1", "localhost")
           for port in (5500, 8765, PORT)}
FILES = {"index.html": "text/html", "style.css": "text/css",
         **{name: "text/javascript" for name in (
             "sibi.js", "kamera.js", "model-sibi.js", "assets/vision.js", "assets/hand-assets.js")},
         **{"assets/" + p.name: "font/woff2" for p in (ROOT / "assets").glob("*.woff2")}}
lock = threading.Lock()


class SibiHandler(BaseHTTPRequestHandler):
    def allowed(self):
        return (self.headers.get("Host") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")
                and self.headers.get("Origin", f"http://127.0.0.1:{PORT}") in ORIGINS)

    def reply(self, data=b"", mime="application/json"):
        self.send_response(200)
        if self.headers.get("Origin") in ORIGINS:
            self.send_header("Access-Control-Allow-Origin", self.headers["Origin"])
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        if not self.allowed():
            return self.send_error(403)
        self.reply()

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        name = urlsplit(self.path).path[1:] or "index.html"
        if name == "ready":
            return self.reply(b'{"sibi":true}')
        if name not in FILES:
            return self.send_error(404)
        self.reply((ROOT / name).read_bytes(), FILES[name])

    def do_POST(self):
        if not self.allowed() or self.headers.get("Origin") not in ORIGINS:
            return self.send_error(403)
        url = urlsplit(self.path)
        if url.path != "/hand" or self.headers.get("Content-Type") != "application/octet-stream":
            return self.send_error(400)
        try:
            size = parse_qs(url.query)
            w, h = int(size["w"][0]), int(size["h"][0])
            length = int(self.headers["Content-Length"])
            if not (0 < w <= 640 and 0 < h <= 1280 and length == w*h*4):
                raise ValueError
            self.connection.settimeout(4)
            rgba = np.frombuffer(self.rfile.read(length), np.uint8).reshape(h, w, 4)
        except (KeyError, TypeError, ValueError, TimeoutError):
            return self.send_error(400)
        # Hanya di RAM. Kembalikan koordinat ke Random Forest yang ada di browser.
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgba[:, :, :3]))
        with lock:
            hands = detector.detect(image).hand_landmarks
        points = [dict(x=p.x, y=p.y, z=p.z) for p in hands[0]] if hands else []
        self.reply(json.dumps(points, allow_nan=False).encode())

    def log_request(self, code="-", size="-"):
        if code != 200:
            super().log_request(code, size)


if __name__ == "__main__":
    # Gunakan model MediaPipe yang sama dengan versi browser.
    bundle = (ROOT / "assets/hand-assets.js").read_text().split("SIBI_HAND = ", 1)[1]
    task = base64.b64decode(json.loads(bundle.strip().rstrip(";"))["task"])
    del bundle
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=task), num_hands=1)
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        with ThreadingHTTPServer(("127.0.0.1", PORT), SibiHandler) as server:
            print(f"SIBI siap di http://127.0.0.1:{PORT}/  •  Ctrl+C untuk berhenti", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass

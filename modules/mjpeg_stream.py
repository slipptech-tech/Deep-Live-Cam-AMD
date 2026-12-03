"""Loopback MJPEG stream for OBS Browser Source (and any HTTP viewer).

OBS hides its own Virtual Camera from the Video Capture Device list, so the
reliable way to get this preview into OBS is a Browser Source pointed at a
local MJPEG URL. Frames are only JPEG-encoded while at least one client is
connected, so the stream costs nothing when OBS is not consuming it.

The server binds to 127.0.0.1 only - nothing is exposed to the network.
"""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

import cv2
import numpy as np

_BOUNDARY = "dlcframeboundary"
_PAGE = (
    "<!doctype html><html><head><meta charset='utf-8'><style>"
    "html,body{margin:0;padding:0;background:#000;overflow:hidden}"
    "img{width:100vw;height:100vh;object-fit:contain;display:block}"
    "</style></head><body><img src='/stream.mjpg' alt='Deep Live Cam'></body></html>"
)


class MjpegStream:
    """Serves the newest processed frame as a multipart MJPEG HTTP stream."""

    def __init__(
        self,
        fps: float,
        port: int = 8765,
        quality: int = 80,
        host: str = "127.0.0.1",
    ) -> None:
        self.host = host
        self.fps = float(max(1.0, fps))
        self.quality = int(quality)
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._clients = 0
        self._running = True
        self._port = int(port)
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._start()

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self._port}/"

    @property
    def is_running(self) -> bool:
        return self._running

    def _start(self) -> None:
        last_error: Optional[Exception] = None
        # The preferred port is usually free; walk a short range in case it
        # is taken by a previous instance still shutting down.
        for port in range(self._port, self._port + 20):
            try:
                server = ThreadingHTTPServer((self.host, port), self._handler())
            except OSError as error:
                last_error = error
                continue
            server.daemon_threads = True
            self._server = server
            self._port = port
            self._thread = threading.Thread(
                target=server.serve_forever, name="obs-mjpeg", daemon=True
            )
            self._thread.start()
            return
        raise RuntimeError(
            f"could not bind a local port for the OBS stream ({last_error})"
        )

    def _handler(self):
        stream = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:  # keep the console quiet
                pass

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    body = _PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path in ("/stream.mjpg", "/stream", "/mjpeg"):
                    self._serve_stream()
                    return
                self.send_error(404)

            def _serve_stream(self) -> None:
                self.send_response(200)
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header(
                    "Content-Type",
                    f"multipart/x-mixed-replace; boundary={_BOUNDARY}",
                )
                self.end_headers()
                stream._add_client()
                period = 1.0 / stream.fps
                try:
                    while stream._running:
                        started = time.perf_counter()
                        jpeg = stream._current()
                        if jpeg is not None:
                            head = (
                                f"--{_BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                                f"Content-Length: {len(jpeg)}\r\n\r\n"
                            ).encode("ascii")
                            self.wfile.write(head)
                            self.wfile.write(jpeg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                        remaining = period - (time.perf_counter() - started)
                        if remaining > 0:
                            time.sleep(remaining)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    stream._remove_client()

        return Handler

    def push(self, frame: Optional[np.ndarray]) -> None:
        """Offer a processed BGR frame; encoding happens only for consumers."""
        if frame is None:
            return
        with self._lock:
            if self._clients <= 0:
                return
        ok, buffer = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
        )
        if not ok:
            return
        with self._lock:
            self._jpeg = buffer.tobytes()

    def _current(self) -> Optional[bytes]:
        with self._lock:
            return self._jpeg

    def _add_client(self) -> None:
        with self._lock:
            self._clients += 1

    def _remove_client(self) -> None:
        with self._lock:
            self._clients = max(0, self._clients - 1)

    def close(self) -> None:
        self._running = False
        server = self._server
        self._server = None
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)

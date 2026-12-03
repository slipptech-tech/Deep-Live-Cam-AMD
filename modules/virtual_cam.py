"""Mirror processed live-preview frames into a virtual camera device.

This lets OBS Studio (and Zoom, Discord, Telegram, ...) use the already
face-swapped preview as a regular webcam. The newest processed frame is
re-sent at a fixed rate by a small daemon thread, so a swap pipeline that
runs below the declared rate never starves the consumer — OBS keeps showing
the last good frame instead of going black.

On Windows pyvirtualcam talks to the "OBS Virtual Camera" driver that ships
with OBS Studio (backend ``obs``); UnityCapture works as an alternative.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import cv2
import numpy as np

try:
    import pyvirtualcam

    _IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - depends on the environment
    pyvirtualcam = None
    _IMPORT_ERROR = str(exc)


def available() -> bool:
    """True when pyvirtualcam itself is importable (driver may still be absent)."""
    return pyvirtualcam is not None


def describe_error(error: Exception) -> str:
    """Turn a backend startup failure into an actionable one-line message."""
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    detail = ("; ".join(lines) or type(error).__name__)[:180]
    return (
        "Virtual camera unavailable - install OBS Studio (it installs the "
        "'OBS Virtual Camera' driver) or UnityCapture, then restart the app. "
        f"Details: {detail}"
    )


class VirtualCamera:
    """Fixed-rate sender that mirrors the latest processed frame to the device."""

    def __init__(
        self,
        width: int,
        height: int,
        fps: float,
        backend: Optional[str] = None,
    ) -> None:
        if pyvirtualcam is None:
            raise RuntimeError(
                "pyvirtualcam is not installed. Install it with: "
                "pip install pyvirtualcam"
                + (f" ({_IMPORT_ERROR})" if _IMPORT_ERROR else "")
            )

        self.width = max(2, int(width))
        self.height = max(2, int(height))
        self.fps = float(max(1.0, fps))
        self._camera = pyvirtualcam.Camera(
            self.width,
            self.height,
            self.fps,
            fmt=pyvirtualcam.PixelFormat.BGR,
            backend=backend,
        )
        self.backend_name = str(getattr(self._camera, "backend", "?"))
        self.device_name = str(getattr(self._camera, "device", "?"))

        self._lock = threading.Lock()
        self._latest: Optional[np.ndarray] = None
        self._stop = threading.Event()
        self._failed = False
        self._thread = threading.Thread(
            target=self._run, name="virtual-camera", daemon=True
        )
        self._thread.start()

    @property
    def is_running(self) -> bool:
        return not self._stop.is_set()

    def push(self, frame: Optional[np.ndarray]) -> None:
        """Hand the newest processed frame to the sender thread."""
        if frame is None or self._failed:
            return
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.ndim == 3 and frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(
                frame, (self.width, self.height), interpolation=cv2.INTER_AREA
            )
        with self._lock:
            # Copy so the UI thread can keep touching its own buffer.
            self._latest = np.ascontiguousarray(frame, dtype=np.uint8).copy()

    def _run(self) -> None:
        blank = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        period = 1.0 / self.fps
        while not self._stop.is_set():
            started = time.perf_counter()
            with self._lock:
                frame = self._latest
                self._latest = None
            try:
                self._camera.send(blank if frame is None else frame)
            except Exception as error:
                print(f"[virtual-cam] send failed: {error}", flush=True)
                self._failed = True
                self._stop.set()
                break
            remaining = period - (time.perf_counter() - started)
            if remaining > 0:
                # Stop-aware wait keeps shutdown prompt.
                self._stop.wait(remaining)
        try:
            self._camera.close()
        except Exception:
            pass

    def close(self) -> None:
        self._stop.set()
        thread = getattr(self, "_thread", None)
        if thread is not None:
            thread.join(timeout=2.0)

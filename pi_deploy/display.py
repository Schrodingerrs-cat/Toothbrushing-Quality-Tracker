"""
Framebuffer display for RPi — writes directly to /dev/fb0, no X11 needed.

Perf notes:
  - Canvas is pre-allocated in __init__ and reused; no 6MB allocation per frame.
  - INTER_NEAREST for large upscales (camera 320x240 -> 1920x1080 is 8x+) — at
    that scale bilinear spends most of its time interpolating pixels the viewer
    can't distinguish anyway. Halves resize cost on Pi Zero.
  - RGB565 conversion uses cv2.cvtColor (C code) instead of NumPy bit shifts.
  - Framebuffer device kept open across frames (one open syscall instead of one
    per frame).
  - Async writer thread: show() returns immediately after handing the frame to
    the worker. Resize + colorspace + fb.write happen off the pipeline thread,
    overlapping with CNN/palm/landmark inference on the main loop.
"""
import threading
import cv2
import numpy as np
from pathlib import Path


class FramebufferDisplay:
    """Write frames directly to /dev/fb0 — no X11 needed."""

    def __init__(self, device="/dev/fb0", async_write: bool = True):
        self.device = device
        fb_name = Path(device).name
        sysfs = Path(f"/sys/class/graphics/{fb_name}")
        vsize = (sysfs / "virtual_size").read_text().strip().split(",")
        self.width, self.height = int(vsize[0]), int(vsize[1])
        self.bpp = int((sysfs / "bits_per_pixel").read_text().strip())
        self.bytes_per_pixel = self.bpp // 8
        self.stride = self.width * self.bytes_per_pixel

        # Pre-allocate the full-screen BGR canvas so we don't alloc 6MB per frame.
        self._canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        # Keep the framebuffer open for the lifetime of this object — one syscall
        # saves a few ms per frame and avoids VFS overhead.
        self._fb = open(self.device, "wb", buffering=0)
        print(f"Framebuffer: {self.width}x{self.height} @ {self.bpp}bpp"
              f"{' async' if async_write else ''}")

        # Async writer: a background thread pulls the latest frame from a
        # single-slot slot and does the expensive resize+convert+write. The
        # main loop's show() call is a pointer swap + event.set().
        self._async = async_write
        self._pending = None
        self._pending_lock = threading.Lock()
        self._pending_evt = threading.Event()
        self._stop = False
        self._drops = 0
        self._writer_thread = None
        if async_write:
            self._writer_thread = threading.Thread(
                target=self._writer_loop, daemon=True, name="FbWriter",
            )
            self._writer_thread.start()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def show(self, frame):
        if self._async:
            with self._pending_lock:
                if self._pending is not None:
                    self._drops += 1
                self._pending = frame
            self._pending_evt.set()
        else:
            self._render_and_write(frame)

    def clear(self):
        # Stop the async worker first so we don't race on the framebuffer.
        self._stop_writer()
        self._canvas[:, :, :] = 0
        raw = self._encode(self._canvas)
        try:
            self._fb.seek(0)
            self._fb.write(raw)
        except Exception:
            pass

    def close(self):
        self._stop_writer()
        try:
            self._fb.close()
        except Exception:
            pass

    def drops(self) -> int:
        return self._drops

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _writer_loop(self):
        while not self._stop:
            if not self._pending_evt.wait(timeout=0.25):
                continue
            with self._pending_lock:
                frame = self._pending
                self._pending = None
                self._pending_evt.clear()
            if frame is None:
                continue
            try:
                self._render_and_write(frame)
            except Exception:
                # Never let an I/O hiccup kill the writer — it'd freeze the UI.
                pass

    def _render_and_write(self, frame):
        h, w = frame.shape[:2]
        scale = min(self.width / w, self.height / h)
        new_w, new_h = int(w * scale), int(h * scale)
        # INTER_NEAREST: for large integer-ish upscales it looks nearly the
        # same as bilinear but is ~2x faster on Pi Zero's ARM.
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

        y_off = (self.height - new_h) // 2
        x_off = (self.width - new_w) // 2
        # Black out only the strips around the scaled frame, never the whole
        # canvas — that'd waste 6MB of memset per frame.
        if y_off > 0:
            self._canvas[:y_off, :, :] = 0
            self._canvas[y_off + new_h:, :, :] = 0
        if x_off > 0:
            self._canvas[y_off:y_off + new_h, :x_off, :] = 0
            self._canvas[y_off:y_off + new_h, x_off + new_w:, :] = 0
        self._canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized

        raw = self._encode(self._canvas)
        self._fb.seek(0)
        self._fb.write(raw)

    def _encode(self, canvas) -> bytes:
        if self.bytes_per_pixel == 4:
            return cv2.cvtColor(canvas, cv2.COLOR_BGR2BGRA).tobytes()
        if self.bytes_per_pixel == 2:
            # C-coded vectorized conversion — ~10x faster than a manual
            # (canvas[:,:,c] >> shift) NumPy path on Pi Zero.
            return cv2.cvtColor(canvas, cv2.COLOR_BGR2BGR565).tobytes()
        return canvas.tobytes()

    def _stop_writer(self):
        if self._writer_thread is None:
            return
        self._stop = True
        self._pending_evt.set()
        self._writer_thread.join(timeout=1.0)
        self._writer_thread = None

    def __del__(self):
        self.close()

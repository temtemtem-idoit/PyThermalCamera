#!/usr/bin/env python3
"""
Camera, decoding and calibration for the Topdon TC002C Duo thermal camera.

No window and no drawing in here: this is the part every program needs.
    thermal_lib.py     pictures, measuring, saving, and the simple ThermalCamera class
    thermal_viewer.py  the live window

The camera is a normal USB (UVC) webcam. In its 512x484 YUYV mode each frame holds:
    rows   0-95  : 16-bit values, 256x192, little-endian, Kelvin * 16
    rows  96-97  : telemetry
    rows  98-481 : 512x384 8-bit thermal image (auto-contrast)
    rows 482-483 : telemetry

Lowest-level use:
    from thermal_core import open_source, Grabber, decode, Calibration

    grab = Grabber(open_source())            # open_source(demo=True) needs no camera
    seq = 0
    while True:
        got = grab.poll(seq)                 # None until a new frame is there
        if got:
            raw, seq = got
            image, camera_c = decode(raw)    # 384x512 uint8, 192x256 degrees C
            break
    grab.stop()

Most programs are shorter with thermal_lib.ThermalCamera.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque

import cv2
import numpy as np

IS_WIN = sys.platform.startswith("win")
IS_MAC = sys.platform == "darwin"

W, H = 512, 484                  # the camera's frame, in YUYV pixels
TEMP_ROWS = (0, 96)              # frame rows holding the 16-bit temperatures
IMG_ROWS = (98, 482)             # frame rows holding the camera's own 8-bit image
TW, TH = 256, 192                # size of the temperature array
FRAME_BYTES = W * H * 2
DEFAULT_FPS = 25.0

CAL_REAL_LIMITS = (-50.0, 600.0)  # believable reference temperatures in C
CAL_WARN_ERROR = 1.0              # a point further than this from the fit is suspicious (C)
CAL_MIN_SPAN = 5.0                # camera C between points before the scale is fitted too
CAL_GAIN_LIMITS = (0.5, 2.0)      # a fitted scale outside this is a bad point, not physics

# names that make a device likely to be the thermal camera (tried first)
_NAME_HINT = re.compile(r"topdon|tc00|thermal|infra|usb camera|uvc", re.I)
_POPEN = {"creationflags": 0x08000000} if IS_WIN else {}   # no console window flashing up


class SourceError(RuntimeError):
    """The camera could not be found or opened, or its stream ended."""


# --------------------------------------------------------------------------
# Frames
# --------------------------------------------------------------------------
def decode(raw):
    """One raw frame -> (image, camera_c).

    image     384x512 uint8, the camera's own auto-contrast picture
    camera_c  192x256 float, degrees C as the camera reports them (uncalibrated)
    """
    raw = np.asarray(raw, np.uint8)
    if raw.size != FRAME_BYTES:
        raise ValueError(f"not a {W}x{H} YUYV frame: {raw.size} bytes instead of {FRAME_BYTES}")
    raw = raw.reshape(H, W, 2)
    kelvin16 = np.ascontiguousarray(raw[TEMP_ROWS[0]:TEMP_ROWS[1]]).view("<u2").reshape(TH, TW)
    return raw[IMG_ROWS[0]:IMG_ROWS[1], :, 0].copy(), kelvin16 / 16.0 - 273.15


def encode(camera_c):
    """The opposite of decode: a raw frame showing these 192x256 temperatures.
    Used by the demo source, and handy for testing code without a camera."""
    camera_c = np.asarray(camera_c, float)
    raw = np.zeros((H, W, 2), np.uint8)
    raw[..., 1] = 128
    kelvin16 = np.clip(np.rint((camera_c + 273.15) * 16), 0, 65535).astype("<u2")
    raw[TEMP_ROWS[0]:TEMP_ROWS[1]] = kelvin16.view(np.uint8).reshape(-1, W, 2)
    lo, hi = float(camera_c.min()), float(camera_c.max())
    gray = ((camera_c - lo) * (255.0 / max(hi - lo, 1e-6))).astype(np.uint8)
    raw[IMG_ROWS[0]:IMG_ROWS[1], :, 0] = cv2.resize(
        gray, (W, IMG_ROWS[1] - IMG_ROWS[0]), interpolation=cv2.INTER_LINEAR)
    return raw


def orient(arr, rot=0, mirror=False):
    """Turn an image or temperature array clockwise by rot * 90 degrees, then mirror it."""
    if rot % 4:
        arr = np.rot90(arr, -(rot % 4))
    if mirror:
        arr = np.fliplr(arr)
    return np.ascontiguousarray(arr)


def spot(temps, box=None):
    """Average temperature of a target: rows r0:r1, columns c0:c1 if box=(r0, r1, c0, c1)
    is given, otherwise the 5x5 pixels in the centre."""
    if box is not None:
        r0, r1, c0, c1 = box
        return float(temps[r0:r1, c0:c1].mean())
    r, c = temps.shape[0] // 2, temps.shape[1] // 2
    return float(temps[r - 2:r + 3, c - 2:c + 3].mean())


# --------------------------------------------------------------------------
# Calibration: real = gain * camera + offset + extra_offset
# --------------------------------------------------------------------------
class Calibration:
    """Corrects the camera's temperatures with reference points.

    One point corrects the offset. Two or more points that are at least
    CAL_MIN_SPAN apart on the camera also correct the scale (least squares).
    With a path, every change is saved there; with path=None nothing is loaded
    or saved (and a fresh one changes nothing: apply() returns its input).

        cal = Calibration("thermal_calibration.json")
        cal.add(camera=3.1, real=0.0)        # stirred ice water
        cal.add(camera=41.0, real=37.2)      # warm water, thermometer
        celsius = cal.apply(camera_c)
    """

    def __init__(self, path=None):
        self.path = path
        self.points = []             # [{"camera": C, "real": C, "noise": C, "time": str}]
        self.gain, self.offset, self.extra_offset = 1.0, 0.0, 0.0
        self.note = ""               # why the last fit is weaker than hoped, or ""
        if path:
            self.load()

    # ---- file -------------------------------------------------------------
    def load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            self.points = [{"camera": float(p["camera"]), "real": float(p["real"]),
                            "noise": float(p.get("noise", 0.0)), "time": str(p.get("time", ""))}
                           for p in data.get("points", [])]
            self.extra_offset = float(data.get("extra_offset", 0.0))
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            print(f"Warning: could not read {self.path} ({e}); starting uncalibrated.")
            self.points, self.extra_offset = [], 0.0
        self._fit()

    def save(self):
        if not self.path:
            return
        tmp = self.path + ".tmp"     # write, then swap: a crash cannot leave half a file
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.as_dict(), f, indent=2)
        os.replace(tmp, self.path)

    # ---- fit --------------------------------------------------------------
    def _fit(self):
        self.gain, self.offset, self.note = 1.0, 0.0, ""
        if not self.points:
            return
        cam = np.array([p["camera"] for p in self.points])
        real = np.array([p["real"] for p in self.points])
        if len(cam) >= 2 and np.ptp(cam) >= CAL_MIN_SPAN:
            gain, offset = np.polyfit(cam, real, 1)
            if CAL_GAIN_LIMITS[0] <= gain <= CAL_GAIN_LIMITS[1]:
                self.gain, self.offset = float(gain), float(offset)
                return
            self.note = (f"The points give an unbelievable scale (x{gain:.2f}), so only the "
                         "offset is corrected. One of them is probably wrong.")
        elif len(cam) >= 2:
            self.note = (f"The points are less than {CAL_MIN_SPAN:g} °C apart on the camera, "
                         "so only the offset is corrected.")
        self.offset = float(np.mean(real - cam))

    def apply(self, camera_c):
        """Camera temperature(s) -> corrected temperature(s). Works on numbers and arrays."""
        return self.gain * camera_c + (self.offset + self.extra_offset)

    def errors(self):
        """For every point: corrected reading minus its real temperature."""
        return [float(self.apply(p["camera"]) - p["real"]) for p in self.points]

    # ---- changes ----------------------------------------------------------
    def add(self, camera, real, noise=0.0):
        """Add a reference point: the camera said `camera` C, it really was `real` C."""
        self.points.append({"camera": float(camera), "real": float(real),
                            "noise": float(noise), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        self.extra_offset = 0.0      # a measured point replaces any hand-set trim
        self._fit()
        self.save()

    def remove(self, index):
        del self.points[index]
        self._fit()
        self.save()

    def nudge(self, delta):
        """Shift all readings by delta C (kept until the next point is added)."""
        self.extra_offset = round(self.extra_offset + delta, 3)
        self.save()

    def reset(self):
        self.points, self.extra_offset = [], 0.0
        self._fit()
        self.save()

    # ---- description ------------------------------------------------------
    def describe(self):
        n = len(self.points)
        extra = f", shifted {self.extra_offset:+.1f} °C by hand" if self.extra_offset else ""
        if not n:
            return ("Not calibrated: the camera's own values" + extra + ".")
        pts = f"{n} point{'s' if n > 1 else ''}"
        if self.gain == 1.0:
            return f"{pts}: offset {self.offset:+.1f} °C{extra}."
        return f"{pts}: real = {self.gain:.3f} x camera {self.offset:+.1f} °C{extra}."

    def as_dict(self):
        return {"gain": self.gain, "offset": self.offset, "extra_offset": self.extra_offset,
                "points": [dict(p) for p in self.points]}


class Sampler:
    """Averages the readings of the last `window` seconds and tells whether they
    hold still, so a calibration point is not taken from a moving picture."""

    def __init__(self, window=1.5, steady=0.3):
        self.window, self.limit = window, steady
        self.samples = deque()       # (time, camera C)

    def clear(self):
        self.samples.clear()

    def add(self, value, now=None):
        now = time.monotonic() if now is None else now
        self.samples.append((now, float(value)))
        while now - self.samples[0][0] > self.window:
            self.samples.popleft()

    def _values(self):
        return np.array([v for _, v in self.samples]) if self.samples else np.array([np.nan])

    @property
    def mean(self):
        return float(self._values().mean())

    @property
    def noise(self):
        """Spread (standard deviation) of the readings in the window, in C."""
        return float(self._values().std())

    @property
    def ready(self):
        """True once the window is nearly full."""
        s = self.samples
        return len(s) >= 8 and s[-1][0] - s[0][0] >= 0.8 * self.window

    @property
    def steady(self):
        """Ready, with little noise and no drift from the first half to the second."""
        if not self.ready:
            return False
        v = self._values()
        half = len(v) // 2
        return bool(v.std() <= self.limit and abs(v[half:].mean() - v[:half].mean()) <= self.limit)


# --------------------------------------------------------------------------
# Sources: each has read() -> raw frame (H, W, 2) uint8 or None, close(), name
# --------------------------------------------------------------------------
class _DemoSource:
    """Synthetic frames: a room at ~22 C, a warm blob wandering around, a cold corner."""

    def __init__(self, fps=None):
        self.name, self.period = "demo", 1.0 / (fps or DEFAULT_FPS)
        self.yy, self.xx = np.mgrid[0:TH, 0:TW].astype(float)
        self.rng = np.random.default_rng(0)
        self.t0 = self.next = time.monotonic()

    def read(self):
        time.sleep(max(0.0, self.next - time.monotonic()))
        self.next = max(self.next + self.period, time.monotonic())
        t = time.monotonic() - self.t0
        cx, cy = TW / 2 + 70 * np.cos(t * 0.5), TH / 2 + 45 * np.sin(t * 0.7)
        temps = (22.0 + self.xx * (1.5 / TW)
                 + 14.0 * np.exp(-((self.xx - cx) ** 2 + (self.yy - cy) ** 2) / (2 * 18.0 ** 2))
                 - 6.0 * np.exp(-((self.xx - 40) ** 2 + (self.yy - 150) ** 2) / (2 * 14.0 ** 2))
                 + self.rng.normal(0.0, 0.08, (TH, TW)))
        return encode(temps)

    def close(self):
        pass


def _as_raw(frame):
    """An OpenCV frame as (H, W, 2) raw bytes, or None if it is not a raw thermal frame."""
    if frame is None or frame.dtype != np.uint8 or frame.size != FRAME_BYTES:
        return None
    return frame.reshape(H, W, 2)


class _OpenCVSource:
    def __init__(self, index, api, fps=None):
        self.name = f"camera {index} (OpenCV)"
        self.cap = cv2.VideoCapture(index, api)
        if not self.cap.isOpened():
            self.cap.release()
            raise SourceError(f"camera {index} did not open")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUY2"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        if fps:
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)        # hand over the bytes untouched
        self.size = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        for _ in range(5):                               # the first frames can be empty
            if self.read() is not None:
                return
        self.cap.release()
        raise SourceError(f"camera {index} ({self.size[0]}x{self.size[1]}) gives no raw "
                          f"{W}x{H} frames")

    def read(self):
        ok, frame = self.cap.read()
        return _as_raw(frame) if ok else None

    def close(self):
        self.cap.release()


class _FFmpegSource:
    """Raw frames from an ffmpeg process (the only way to get them on macOS)."""

    def __init__(self, exe, target, label, fps=None, timeout=10.0):
        self.name = f"{label} (ffmpeg)"
        if IS_MAC:
            inp = ["-f", "avfoundation", "-framerate", f"{fps or DEFAULT_FPS:g}",
                   "-video_size", f"{W}x{H}", "-pixel_format", "yuyv422", "-i", f"{target}:none"]
        elif IS_WIN:
            inp = (["-f", "dshow", "-video_size", f"{W}x{H}", "-pixel_format", "yuyv422"]
                   + (["-framerate", f"{fps:g}"] if fps else []) + ["-i", f"video={target}"])
        else:
            inp = (["-f", "v4l2", "-input_format", "yuyv422", "-video_size", f"{W}x{H}"]
                   + (["-framerate", f"{fps:g}"] if fps else []) + ["-i", str(target)])
        self.log = tempfile.TemporaryFile()
        self.proc = subprocess.Popen(
            [exe, "-hide_banner", "-loglevel", "error", *inp,
             "-f", "rawvideo", "-pix_fmt", "yuyv422", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=self.log, **_POPEN)
        first = []
        t = threading.Thread(target=lambda: first.append(self.proc.stdout.read(FRAME_BYTES)),
                             daemon=True)
        t.start()
        t.join(timeout)
        if not first or len(first[0]) < FRAME_BYTES:
            self.close()
            raise SourceError(self.errors() or f"{label} sent no {W}x{H} frame")
        self.first = first[0]

    def errors(self):
        self.log.seek(0)
        return self.log.read().decode(errors="replace").strip()

    def read(self):
        data, self.first = self.first or self.proc.stdout.read(FRAME_BYTES), None
        if len(data) < FRAME_BYTES:
            last = self.errors().splitlines()[-1:]
            raise SourceError(" ".join(["The camera stream ended (unplugged?)."] + last))
        return np.frombuffer(data, np.uint8).reshape(H, W, 2)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(2)
            except subprocess.TimeoutExpired:
                self.proc.kill()


# --------------------------------------------------------------------------
# Finding and opening the camera
# --------------------------------------------------------------------------
def _ffmpeg_names(exe):
    """[(index, name)] of the video devices ffmpeg knows."""
    if not (IS_MAC or IS_WIN):
        paths = sorted(glob.glob("/dev/video*"), key=lambda p: int(re.sub(r"\D", "", p) or 0))
        return [(int(re.sub(r"\D", "", p) or 0), p) for p in paths]
    cmd = ([exe, "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""]
           if IS_MAC else
           [exe, "-hide_banner", "-list_devices", "true", "-f", "dshow", "-i", "dummy"])
    try:
        out = subprocess.run(cmd, capture_output=True, timeout=20, stdin=subprocess.DEVNULL,
                             **_POPEN).stderr.decode(errors="replace")
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SourceError(f"ffmpeg could not list the cameras: {e}")
    if IS_MAC:
        video = out.split("AVFoundation video devices:")[-1].split("AVFoundation audio devices:")[0]
        found = [(int(i), n.strip()) for i, n in re.findall(r"\]\s*\[(\d+)\]\s*(.+)", video)]
        return [(i, n) for i, n in found if not n.lower().startswith("capture screen")]
    names = re.findall(r'"([^"@][^"]*)"\s*\(video\)', out)
    if not names:                    # older ffmpeg: a "video devices" block without the tag
        block = out.split("DirectShow video devices")[-1].split("DirectShow audio devices")[0]
        names = re.findall(r'\]\s+"([^"@][^"]*)"', block)
    return list(enumerate(names))


def _need_ffmpeg():
    exe = shutil.which("ffmpeg")
    if not exe:
        raise SourceError("ffmpeg is not installed. "
                          + ("Install it with:  brew install ffmpeg" if IS_MAC else
                             "Install it with:  winget install Gyan.FFmpeg" if IS_WIN else
                             "Install it with your package manager."))
    return exe


def _ffmpeg_targets(exe, device):
    """[(target, label)] to try, the likeliest thermal camera first."""
    names = _ffmpeg_names(exe)
    if device is None:
        names.sort(key=lambda d: not _NAME_HINT.search(d[1]))
        return [(str(i) if IS_MAC else n, n) for i, n in names]
    if isinstance(device, int):
        by_index = dict(names)
        if IS_MAC:
            return [(str(device), by_index.get(device, f"camera {device}"))]
        if device not in by_index:
            raise SourceError(f"There is no camera {device}. Try --list-devices.")
        return [(by_index[device], by_index[device])]
    return [(device, device)]


def _try_ffmpeg(exe, target, label, fps):
    try:
        return _FFmpegSource(exe, target, label, fps)
    except SourceError as e:
        # macOS refuses a frame rate the mode does not have, and lists the ones it has
        m = re.search(rf"{W}x{H}@\[(\d+(?:\.\d+)?)", str(e))
        if not (IS_MAC and m) or float(m.group(1)) == (fps or DEFAULT_FPS):
            raise
        return _FFmpegSource(exe, target, label, float(m.group(1)))


def _open_ffmpeg(device, fps):
    exe = _need_ffmpeg()
    targets = _ffmpeg_targets(exe, device)
    problems = []
    for target, label in targets:
        try:
            return _try_ffmpeg(exe, target, label, fps)
        except SourceError as e:
            problems.append(f"  {label}: {(str(e).splitlines() or ['no frames'])[-1]}")
    msg = (f"No camera gave {W}x{H} raw thermal frames through ffmpeg. Is the thermal camera "
           "plugged in?" if targets else "ffmpeg found no camera. Is the thermal camera plugged in?")
    if IS_MAC:
        msg += ("\nmacOS may also need camera permission for this terminal / editor "
                "(System Settings > Privacy & Security > Camera).")
    raise SourceError("\n".join([msg] + problems))


def _opencv_apis():
    if IS_WIN:
        return [cv2.CAP_MSMF, cv2.CAP_DSHOW]
    return [cv2.CAP_AVFOUNDATION] if IS_MAC else [cv2.CAP_V4L2]


def _quiet_opencv():
    try:                             # probing cameras that are not there is noisy otherwise
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except AttributeError:
        pass


def _open_opencv(device, fps):
    if isinstance(device, str):
        raise SourceError(f"OpenCV needs a camera number, not a name ({device!r}).")
    _quiet_opencv()
    for index in (range(10) if device is None else [device]):
        for api in _opencv_apis():
            try:
                return _OpenCVSource(index, api, fps)
            except SourceError:
                pass
    which = "No camera" if device is None else f"Camera {device} did not"
    raise SourceError(f"{which} gave {W}x{H} raw thermal frames through OpenCV. Is the "
                      "thermal camera plugged in? Try --list-devices.")


def _parse_device(device):
    if device is None or (isinstance(device, str) and device.strip().lower() in ("", "auto")):
        return None
    if isinstance(device, str) and device.strip().isdigit():
        return int(device)
    return device


def open_source(device=None, backend="auto", fps=None, demo=False):
    """Open the thermal camera and return a source for Grabber.

    device   None / "auto": find the thermal camera; a number: that camera;
             a name: that camera through ffmpeg
    backend  "auto" (ffmpeg on macOS; OpenCV, then ffmpeg, elsewhere), "ffmpeg", "opencv"
    fps      frame rate to ask for (default: 25 on macOS, the camera's own elsewhere)
    demo     synthetic frames, no camera needed
    Raises SourceError with a readable explanation if no camera can be opened.
    """
    try:
        fps = float(fps) if fps not in (None, "") else None
    except ValueError:
        raise SourceError(f"The frame rate must be a number, not {fps!r}.")
    if demo:
        return _DemoSource(fps)
    device = _parse_device(device)
    if backend == "auto":
        order = ["ffmpeg"] if IS_MAC else ["opencv"] + ["ffmpeg"] * bool(shutil.which("ffmpeg"))
    else:
        order = [backend]
    problems = []
    for name in order:
        try:
            src = (_open_ffmpeg if name == "ffmpeg" else _open_opencv)(device, fps)
            print(f"Using {src.name}.")
            return src
        except SourceError as e:
            problems.append(str(e))
    raise SourceError("\n".join(problems))


def list_devices():
    """Print the cameras and whether each one is the thermal camera (this opens every
    camera for a moment). Returns [{"device", "name", "backend", "thermal"}]."""
    found = []
    if IS_MAC or (shutil.which("ffmpeg") and not IS_WIN):
        exe = _need_ffmpeg()
        for index, name in _ffmpeg_names(exe):
            target = str(index) if IS_MAC else name
            try:
                _try_ffmpeg(exe, target, name, None).close()
                thermal = True
            except SourceError:
                thermal = False
            found.append({"device": index, "name": name, "backend": "ffmpeg", "thermal": thermal})
    else:
        _quiet_opencv()
        for index in range(10):
            for api in _opencv_apis():
                cap = cv2.VideoCapture(index, api)
                opened = cap.isOpened()
                size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                cap.release()
                if not opened:
                    continue
                try:
                    _OpenCVSource(index, api).close()
                    thermal = True
                except SourceError:
                    thermal = False
                found.append({"device": index, "name": f"camera {index}, {size[0]}x{size[1]}",
                              "backend": "opencv", "thermal": thermal})
                break
    if not found:
        print("No camera found.")
    for d in found:
        print(f"  {d['device']}: {d['name']}" + ("   <-- thermal camera" if d["thermal"] else ""))
    if found and not any(d["thermal"] for d in found):
        print(f"None of them gives {W}x{H} raw thermal frames.")
    return found


class Grabber:
    """Reads frames in the background and always holds the newest one, so a slow
    program never works on old pictures.

        got = grab.poll(seq)     # None, or (raw, seq) when there is a frame newer than seq
    """

    def __init__(self, src):
        self.src, self.fps = src, 0.0
        self.raw, self.seq, self.error = None, 0, None
        self.lock, self.running = threading.Lock(), True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        last = None
        while self.running:
            try:
                raw = self.src.read()
            except Exception as e:           # the stream ended: report it through poll()
                if self.running:
                    self.error = str(e) or type(e).__name__
                return
            if raw is None:
                time.sleep(0.005)
                continue
            now = time.monotonic()
            if last is not None and now > last:
                rate = 1.0 / (now - last)
                self.fps = rate if self.fps == 0 else 0.9 * self.fps + 0.1 * rate
            last = now
            with self.lock:
                self.raw, self.seq = raw, self.seq + 1

    def poll(self, seq=0):
        """The newest frame as (raw, seq) if it is newer than `seq`, otherwise None.
        Raises RuntimeError if the camera stopped."""
        if self.error:
            raise RuntimeError(self.error)
        with self.lock:
            if self.raw is not None and self.seq != seq:
                return self.raw, self.seq
        return None

    def stop(self):
        self.running = False
        self.thread.join(1.0)
        self.src.close()
        self.thread.join(1.0)

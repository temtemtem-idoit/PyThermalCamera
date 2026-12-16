#!/usr/bin/env python3
"""
Everything the thermal viewer can do, as plain functions for your own programs:
reading calibrated temperatures, measuring, colouring, saving and recording.
No window is opened here (thermal_viewer.py is the window, and uses this file).

Quick start:
    from thermal_lib import ThermalCamera

    with ThermalCamera() as cam:               # ThermalCamera(demo=True): no camera needed
        frame = cam.read()                     # one frame, calibrated, in degrees C
        print(frame.centre, frame.max, frame.min, frame.mean)
        print(frame.at(128, 96))               # temperature at column 128, row 96
        print(frame.box(100, 80, 140, 120))    # (min, max, mean) inside a box
        x, y, t = frame.hottest
        frame.save("measurements")             # PNG + CSV + NPY + JSON, like Capture
        picture = frame.render()               # BGR image, as the viewer shows it

    # measure for a minute, one averaged reading per second
    with ThermalCamera() as cam:
        for i in range(60):
            print(i, cam.read(average=25).centre)

    # the pieces also work on any array of temperatures
    from thermal_lib import colorize, render, save_capture
    picture = colorize(temps, 20, 40, "Turbo", size=(512, 384))

Coordinates: x is the column (0-255, left to right), y is the row (0-191, top
to bottom) of the 256x192 temperature array, after rotation / mirroring.
"""
import json
import math
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from thermal_core import (Calibration, Grabber, Sampler, SourceError, decode,
                          open_source, orient, spot)

CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thermal_calibration.json")
BAR_W = 84                       # width of the colour-scale strip
MIN_SPAN = 0.5                   # smallest colour range in C (avoids amplifying noise)
FONT = cv2.FONT_HERSHEY_SIMPLEX

COLORMAPS = [
    ("Inferno", cv2.COLORMAP_INFERNO),
    ("Jet", cv2.COLORMAP_JET),
    ("Hot", cv2.COLORMAP_HOT),
    ("Magma", cv2.COLORMAP_MAGMA),
    ("Turbo", cv2.COLORMAP_TURBO),
    ("Rainbow", cv2.COLORMAP_RAINBOW),
    ("Bone", cv2.COLORMAP_BONE),
]


def colormap_id(colormap):
    """OpenCV colormap for a name from COLORMAPS (any case); numbers pass through."""
    if not isinstance(colormap, str):
        return colormap
    for name, cmap in COLORMAPS:
        if name.lower() == colormap.lower():
            return cmap
    raise ValueError(f"unknown colormap {colormap!r}; choose from "
                     + ", ".join(n for n, _ in COLORMAPS))


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------
def fmt(c):
    """Temperatures are always shown in degrees Celsius."""
    return f"{c:.1f}°C"


def text_width(text, scale):
    """Pixel width of text drawn by put_text (which draws ° as a small circle)."""
    w = 0
    parts = text.split("°")
    for i, part in enumerate(parts):
        if part:
            w += cv2.getTextSize(part, FONT, scale, 1)[0][0]
        if i < len(parts) - 1:
            w += 2 * max(2, round(scale * 4)) + 2
    return w


def put_text(img, text, org, scale, color, thick):
    """cv2.putText, but with a real degree sign (Hershey fonts have none)."""
    x, y = org
    parts = text.split("°")
    for i, part in enumerate(parts):
        if part:
            cv2.putText(img, part, (x, y), FONT, scale, color, thick, cv2.LINE_AA)
            x += cv2.getTextSize(part, FONT, scale, 1)[0][0]
        if i < len(parts) - 1:
            r = max(2, round(scale * 4))
            cv2.circle(img, (x + r + 1, y - round(scale * 22) + r), r, color,
                       max(1, thick - 1), cv2.LINE_AA)
            x += 2 * r + 2


def label(img, text, org, scale=0.5, color=(255, 255, 255)):
    """Text with a black outline, readable on any background."""
    # Outline from shifted copies: a thicker stroke would be wider than the
    # text on top of it in newer OpenCV versions.
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)):
        put_text(img, text, (x + dx, y + dy), scale, (0, 0, 0), 1)
    put_text(img, text, org, scale, color, 1)


def marker(img, pt, color, text):
    """A cross at pt with a label next to it."""
    x, y = pt
    cv2.drawMarker(img, (x, y), (0, 0, 0), cv2.MARKER_CROSS, 16, 3)
    cv2.drawMarker(img, (x, y), color, cv2.MARKER_CROSS, 14, 1)
    tw = text_width(text, 0.45)
    tx = max(2, min(x + 8, img.shape[1] - tw - 4))
    ty = max(y - 8, 15)
    label(img, text, (tx, ty), 0.45, color)


def colour_bar(height, lo, hi, colormap="Inferno", locked=False):
    """The colour-scale strip (BAR_W wide) for the range lo..hi."""
    bar = np.zeros((height, BAR_W, 3), np.uint8)
    top, bottom = 24, height - 24
    grad = np.linspace(255, 0, bottom - top).astype(np.uint8)[:, None]
    strip = cv2.applyColorMap(np.repeat(grad, 16, axis=1), colormap_id(colormap))
    bar[top:bottom, 6:22] = strip
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = int(top + frac * (bottom - top - 1))
        cv2.line(bar, (22, y), (27, y), (200, 200, 200), 1)
        label(bar, fmt(hi - frac * (hi - lo)), (29, y + 4), 0.38)
    label(bar, "FIXED" if locked else "auto", (8, 16), 0.4,
          (0, 200, 255) if locked else (180, 180, 180))
    return bar


def help_box(img, lines):
    x0, y0, lh = 12, 60, 20
    h = lh * len(lines) + 14
    roi = img[y0:y0 + h, x0:x0 + 340]
    roi[:] = (roi * 0.35).astype(np.uint8)
    for i, line in enumerate(lines):
        label(img, line, (x0 + 10, y0 + 20 + i * lh), 0.45)


# --------------------------------------------------------------------------
# Colouring and measuring
# --------------------------------------------------------------------------
def colour_range(temps, lock=None):
    """(lo, hi) of the colour scale: `lock` if given, otherwise the coldest and
    hottest value in temps. Always at least MIN_SPAN wide."""
    lo, hi = lock if lock else (float(np.min(temps)), float(np.max(temps)))
    if hi - lo < MIN_SPAN:
        mid = (hi + lo) / 2
        lo, hi = mid - MIN_SPAN / 2, mid + MIN_SPAN / 2
    return lo, hi


def colorize(temps, lo=None, hi=None, colormap="Inferno", size=None):
    """Temperatures -> BGR picture. lo/hi: colour range in C (default: the
    coldest and hottest value). size=(width, height) enlarges it smoothly."""
    if lo is None or hi is None:
        lo, hi = colour_range(temps)
    temps = np.asarray(temps, np.float32)
    if size is not None:
        temps = cv2.resize(temps, tuple(size), interpolation=cv2.INTER_CUBIC)
    gray = np.clip((temps - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    return cv2.applyColorMap(gray, colormap_id(colormap))


def box_cells(box, sh, sw):
    """Rows r0:r1 and columns c0:c1 covered by box=(u0, v0, u1, v1), given as
    fractions (0..1) of the picture, in an array of sh rows and sw columns."""
    u0, v0, u1, v1 = box
    r0, c0 = min(int(v0 * sh), sh - 1), min(int(u0 * sw), sw - 1)
    return r0, max(r0 + 1, math.ceil(v1 * sh)), c0, max(c0 + 1, math.ceil(u1 * sw))


@dataclass
class Rendered:
    """What render() returns."""
    canvas: np.ndarray           # the picture with overlay, plus the colour scale
    view: np.ndarray             # the picture with overlay, without the colour scale
    clean: np.ndarray            # the picture alone
    lo: float                    # colour range used
    hi: float
    size: tuple                  # (width, height) of view / clean
    min: float
    max: float
    mean: float
    centre: float


def render(temps, image=None, *, zoom=2.0, colormap="Inferno", lock=None, use_camera=False,
           overlay=True, bar=True, pins=(), box=None, cursor=None, drag=None, help_lines=None):
    """Draw temperatures the way the viewer does.

    temps       2-D array of degrees C
    image       the camera's own 8-bit picture (only needed for use_camera=True)
    zoom        1.0 gives two picture pixels per temperature pixel (512x384)
    lock        (lo, hi) fixed colour range, or None to follow the scene
    use_camera  colour the camera's own picture instead of the temperatures
    overlay     draw max / min / centre markers and the readings
    bar         append the colour scale on the right (never with use_camera)
    pins        [(u, v)] measuring spots, as fractions (0..1) of the picture
    box         (u0, v0, u1, v1) measuring box, as fractions of the picture
    cursor      (x, y) picture pixel whose temperature to show
    drag        ((x0, y0), (x1, y1)) rectangle being drawn, in picture pixels
    """
    sh, sw = temps.shape
    disp_w, disp_h = int(sw * 2 * zoom), int(sh * 2 * zoom)
    to_disp = lambda r, c: (int((c + 0.5) * disp_w / sw), int((r + 0.5) * disp_h / sh))
    t_min, t_max, t_mean = float(temps.min()), float(temps.max()), float(temps.mean())
    centre = spot(temps)
    cmap = colormap_id(colormap)
    use_camera = use_camera and image is not None
    lo, hi = colour_range(temps, lock)

    if use_camera:
        gray = cv2.resize(image, (disp_w, disp_h), interpolation=cv2.INTER_CUBIC)
        view = cv2.applyColorMap(gray, cmap)
    else:
        view = colorize(temps, lo, hi, cmap, (disp_w, disp_h))
    clean = view.copy()

    if overlay:
        # hottest and coldest spots, and the centre cross
        hr, hc = np.unravel_index(np.argmax(temps), temps.shape)
        cr, cc = np.unravel_index(np.argmin(temps), temps.shape)
        marker(view, to_disp(hr, hc), (0, 0, 255), fmt(t_max))
        marker(view, to_disp(cr, cc), (255, 128, 0), fmt(t_min))
        marker(view, (disp_w // 2, disp_h // 2), (255, 255, 255), fmt(centre))

        for i, (u, v) in enumerate(pins, 1):
            r, c = min(int(v * sh), sh - 1), min(int(u * sw), sw - 1)
            marker(view, (int(u * disp_w), int(v * disp_h)), (0, 255, 0),
                   f"{i}: {fmt(temps[r, c])}")

        if box:
            u0, v0, u1, v1 = box
            r0, r1, c0, c1 = box_cells(box, sh, sw)
            region = temps[r0:r1, c0:c1]
            p0 = (int(u0 * disp_w), int(v0 * disp_h))
            p1 = (int(u1 * disp_w), int(v1 * disp_h))
            cv2.rectangle(view, p0, p1, (0, 0, 0), 3)
            cv2.rectangle(view, p0, p1, (0, 255, 0), 1)
            br, bc = np.unravel_index(np.argmax(region), region.shape)
            cv2.drawMarker(view, to_disp(r0 + br, c0 + bc), (0, 0, 255),
                           cv2.MARKER_TILTED_CROSS, 10, 1)
            text = (f"max {fmt(region.max())}  min {fmt(region.min())}  "
                    f"avg {fmt(region.mean())}")
            ty = p0[1] - 6 if p0[1] > 64 else p1[1] + 16
            tx = max(2, min(p0[0] + 2, disp_w - text_width(text, 0.42) - 4))
            label(view, text, (tx, min(ty, disp_h - 6)), 0.42, (0, 255, 0))

        if drag:
            cv2.rectangle(view, tuple(drag[0]), tuple(drag[1]), (0, 255, 0), 1)

        if cursor is not None:
            mx, my = cursor
            if 0 <= mx < disp_w and 0 <= my < disp_h:
                r = min(int(my * sh / disp_h), sh - 1)
                c = min(int(mx * sw / disp_w), sw - 1)
                marker(view, (mx, my), (0, 255, 255), fmt(temps[r, c]))

        label(view, f"Max {fmt(t_max)}  Min {fmt(t_min)}  Avg {fmt(t_mean)}", (10, 20))
        if help_lines:
            help_box(view, help_lines)

    canvas = view
    if bar and not use_camera:
        canvas = np.hstack([view, colour_bar(disp_h, lo, hi, cmap, lock is not None)])
    return Rendered(canvas, view, clean, lo, hi, (disp_w, disp_h), t_min, t_max, t_mean, centre)


# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------
def unique_base(outdir="."):
    """outdir/thermal_<timestamp>, with a suffix if that name is already taken."""
    base = os.path.join(outdir, "thermal_" + time.strftime("%Y%m%d-%H%M%S"))
    cand, n = base, 1
    while any(f.startswith(os.path.basename(cand)) for f in os.listdir(outdir)):
        n += 1
        cand = f"{base}-{n}"
    return cand


def _imwrite(path, img):
    if not cv2.imwrite(path, img):           # OpenCV reports failure without raising
        raise OSError(f"could not write {path}")


def save_capture(outdir, temps, canvas=None, clean=None, info=None):
    """Save one measurement and return the common start of the file names:
        <base>.png           picture with overlay and colour scale
        <base>_clean.png     picture alone
        <base>_celsius.csv   temperatures in C (spreadsheet)
        <base>_celsius.npy   temperatures in C (numpy.load)
        <base>_info.json     time, min / max / mean, plus whatever is in `info`
    Without canvas / clean the default rendering of temps is saved."""
    os.makedirs(outdir, exist_ok=True)
    if canvas is None or clean is None:
        r = render(temps)
        canvas = r.canvas if canvas is None else canvas
        clean = r.clean if clean is None else clean
    base = unique_base(outdir)
    _imwrite(base + ".png", canvas)
    _imwrite(base + "_clean.png", clean)
    np.savetxt(base + "_celsius.csv", temps, fmt="%.2f", delimiter=",")
    np.save(base + "_celsius.npy", temps)
    meta = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **(info or {}),
            "min": float(temps.min()), "max": float(temps.max()), "mean": float(temps.mean())}
    with open(base + "_info.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return base


class Recorder:
    """Writes pictures to an .mp4. Every picture is brought to the size of the first.

        with Recorder("run.mp4", fps=25) as rec:
            rec.write(frame.render())
    """

    def __init__(self, path, fps=25.0, size=None):
        self.path, self.fps, self.size, self.writer = path, float(fps), size, None
        if size:
            self._open()

    def _open(self):
        writer = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
        if not writer.isOpened():
            raise OSError(f"could not start recording to {self.path}")
        self.writer = writer

    def write(self, img):
        if self.writer is None:
            self.size = (img.shape[1], img.shape[0])
            self._open()
        if (img.shape[1], img.shape[0]) != self.size:
            img = cv2.resize(img, self.size)
        self.writer.write(img)

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# --------------------------------------------------------------------------
# The camera as one object
# --------------------------------------------------------------------------
@dataclass
class Frame:
    """One measurement. temps is what you normally want."""
    temps: np.ndarray            # degrees C, calibrated, 2-D (192x256 unless rotated)
    camera_temps: np.ndarray     # degrees C as the camera reported them
    image: np.ndarray            # the camera's own 8-bit picture
    time: float                  # time.time() when the frame was read
    info: dict = field(default_factory=dict)     # calibration etc., saved by save()

    @property
    def min(self):
        return float(self.temps.min())

    @property
    def max(self):
        return float(self.temps.max())

    @property
    def mean(self):
        return float(self.temps.mean())

    @property
    def centre(self):
        """Average of the 5x5 pixels in the middle."""
        return spot(self.temps)

    @property
    def hottest(self):
        """(x, y, temperature) of the hottest pixel."""
        y, x = np.unravel_index(np.argmax(self.temps), self.temps.shape)
        return int(x), int(y), float(self.temps[y, x])

    @property
    def coldest(self):
        """(x, y, temperature) of the coldest pixel."""
        y, x = np.unravel_index(np.argmin(self.temps), self.temps.shape)
        return int(x), int(y), float(self.temps[y, x])

    def at(self, x, y, size=1):
        """Temperature at column x, row y; size=5 averages the 5x5 pixels around it."""
        h = size // 2
        region = self.temps[max(y - h, 0):y + h + 1, max(x - h, 0):x + h + 1]
        if not region.size:
            raise IndexError(f"({x}, {y}) is outside the {self.temps.shape[1]}x"
                             f"{self.temps.shape[0]} picture")
        return float(region.mean())

    def box(self, x0, y0, x1, y1):
        """(min, max, mean) of columns x0..x1-1 and rows y0..y1-1."""
        region = self.temps[min(y0, y1):max(y0, y1), min(x0, x1):max(x0, x1)]
        if not region.size:
            raise IndexError("the box is empty or outside the picture")
        return float(region.min()), float(region.max()), float(region.mean())

    def _rendered(self, pins=(), box=None, **options):
        sh, sw = self.temps.shape
        pins = [((x + 0.5) / sw, (y + 0.5) / sh) for x, y in pins]
        if box:
            x0, y0, x1, y1 = box
            box = (min(x0, x1) / sw, min(y0, y1) / sh, max(x0, x1) / sw, max(y0, y1) / sh)
        return render(self.temps, self.image, pins=pins, box=box, **options)

    def render(self, range=None, pins=(), box=None, **options):
        """BGR picture as in the viewer. range=(lo, hi) fixes the colours; pins
        [(x, y)] and box (x0, y0, x1, y1) are in temperature pixels. Other
        options as in thermal_lib.render (zoom, colormap, overlay, bar, ...)."""
        return self._rendered(pins, box, lock=range, **options).canvas

    def save(self, outdir=".", **options):
        """Save picture + data (see save_capture); options as for render().
        Returns the common start of the file names."""
        options["lock"] = options.pop("range", None)
        r = self._rendered(options.pop("pins", ()), options.pop("box", None), **options)
        return save_capture(outdir, self.temps, r.canvas, r.clean, self.info)


class ThermalCamera:
    """The thermal camera, giving calibrated temperatures.

    device, backend, fps, demo   as in thermal_core.open_source
    calibration   True: the viewer's saved calibration (thermal_calibration.json);
                  False / None: the camera's own values; a path: that file;
                  or a thermal_core.Calibration
    offset        extra offset in C added to every reading
    rotate        quarter turns clockwise (0-3);  mirror: flip left-right
    """

    def __init__(self, device=None, backend="auto", fps=None, demo=False,
                 calibration=True, offset=0.0, rotate=0, mirror=False):
        if isinstance(calibration, Calibration):
            self.cal = calibration
        else:
            self.cal = Calibration(CAL_FILE if calibration is True else calibration or None)
        self.offset, self.rotate, self.mirror = float(offset), int(rotate) % 4, bool(mirror)
        self.grab = Grabber(open_source(device, backend, fps, demo))
        self.seq = 0

    @property
    def fps(self):
        """Frames per second the camera is delivering."""
        return self.grab.fps

    def _next(self, timeout):
        """Wait for a frame newer than the last one read; return (image, camera_c)."""
        end = time.monotonic() + timeout
        while True:
            try:
                got = self.grab.poll(self.seq)
            except RuntimeError as e:
                raise SourceError(str(e)) from None
            if got:
                raw, self.seq = got
                return decode(raw)
            if time.monotonic() > end:
                raise SourceError("No frame from the camera (is it still plugged in?).")
            time.sleep(0.002)

    def read(self, average=1, timeout=8.0):
        """The next new frame. average=N averages N consecutive frames (less noise;
        N frames take N / fps seconds). Raises SourceError if the camera stops."""
        image, cam = self._next(timeout)
        if average > 1:
            cam = cam.copy()
            for _ in range(average - 1):
                image, more = self._next(timeout)
                cam += more
            cam /= average
        cam = orient(cam, self.rotate, self.mirror)
        info = {"formula": "celsius = gain * camera + offset + extra_offset + run_offset",
                "calibration": self.cal.as_dict(), "run_offset": self.offset,
                "frames_averaged": int(max(average, 1)),
                "rotation_deg": self.rotate * 90, "mirror": self.mirror}
        return Frame(self.cal.apply(cam) + self.offset, cam,
                     orient(image, self.rotate, self.mirror), time.time(), info)

    def frames(self, average=1):
        """Endless stream of frames:  for frame in cam.frames(): ..."""
        while True:
            yield self.read(average)

    def calibrate(self, real, box=None, timeout=15.0):
        """Add a calibration point: what the centre (or box=(x0, y0, x1, y1)) shows
        really has `real` degrees C. Waits until the reading holds still and
        raises ValueError if it does not within `timeout` seconds. Returns the
        camera's own reading that was used."""
        sampler, end = Sampler(), time.monotonic() + timeout
        while not sampler.steady:
            if time.monotonic() > end:
                raise ValueError(f"the reading did not hold still (±{sampler.noise:.1f} °C); "
                                 "keep the camera and the object still")
            _, cam = self._next(timeout)
            cam = orient(cam, self.rotate, self.mirror)
            cells = None
            if box:
                x0, y0, x1, y1 = box
                cells = (min(y0, y1), max(y0, y1), min(x0, x1), max(x0, x1))
            sampler.add(spot(cam, cells))
        self.cal.add(sampler.mean, real, sampler.noise)
        return sampler.mean

    def close(self):
        self.grab.stop()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def snapshot(average=1, **camera_options):
    """Open the camera, read one frame, close it again. Options as for ThermalCamera."""
    with ThermalCamera(**camera_options) as cam:
        return cam.read(average)

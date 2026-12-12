#!/usr/bin/env python3
"""
Live viewer for the Topdon TC002C Duo thermal camera, with temperature readout
in degrees Celsius.

The camera shows up as a normal USB (UVC) webcam. In its 512x484 YUYV mode
each frame holds:
    rows   0-95  : 16-bit values, 256x192, little-endian, Kelvin * 16
    rows  96-97  : telemetry
    rows  98-481 : 512x384 8-bit thermal image (auto-contrast)
    rows 482-483 : telemetry
Temperature in C = raw / 16 - 273.15, then corrected by the calibration
(see "Calibration" below), because the camera's own values can be far off.

Setup:
    pip install opencv-python numpy
    macOS:   brew install ffmpeg    (OpenCV cannot hand over raw YUYV bytes there)
    Windows: nothing else needed. OpenCV reads raw frames through Media
             Foundation (then DirectShow). If neither gives raw frames, the
             viewer falls back to ffmpeg when it is installed:
             winget install Gyan.FFmpeg
    Linux:   nothing else needed (V4L2)

Usage:
    python thermal_viewer.py                  (finds the thermal camera itself)
    python thermal_viewer.py --list-devices   (shows which camera is which)
    python thermal_viewer.py --device 1
    python thermal_viewer.py --range 20 40    (fixed colour range 20-40 C)
    python thermal_viewer.py --demo           (no camera needed)

Control panel on the right of the picture:
    Capture       save PNG + CSV + NPY (temperatures in C) + a JSON file with
                  the calibration that was applied
    Record video  start / stop a video
    Colour range  "Lock range" keeps the colours fixed; type Min and Max (or use
                  the arrows / presets). Unlocked, the range follows the scene.
    Colours       choose the palette
    Calibration   point the centre cross at something of known temperature (or
                  drag a box over it), hold still until the panel says "steady",
                  type that temperature, press Calibrate. The reading is averaged
                  over 1.5 s. One point corrects the offset; a second point at a
                  clearly different temperature (> 5 C apart on the camera) also
                  corrects the scale; more points make the fit more reliable.
                  The list shows every point and how far it lies from the fit
                  (red = more than 1 C); select one and press Remove point to
                  drop a bad one. Saved in thermal_calibration.json next to this
                  file. Good references: stirred ice water (0 C) and warm water
                  measured with a thermometer; shiny metal reads wrong.

Keys (when not typing in a field):
    q / Esc  quit                     ?  show/hide help
    s        capture                  r  start / stop recording
    c / v    next / previous colours  m  colour by temperature / camera image
    l        lock / unlock range      g  type a range
    1 / 2    range bottom -/+ 1 C     3 / 4  range top -/+ 1 C
    5 / 6    move the whole range -/+ 1 C
    k        calibrate                [ ]  offset -/+ 0.5 C (saved with the calibration)
    a        temporal averaging (less noise)
    o        rotate 90 degrees        x  mirror
    h        hide / show overlay
Mouse:
    hover        read the temperature under the cursor
    click        pin a measuring spot (up to 6)
    drag         measure a box (min / max / average inside it)
    right-click  clear spots and box
    wheel over the colour scale: upper half moves the top, lower half the bottom
"""
import argparse
import json
import math
import os
import re
import sys
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np

# camera, decoding and calibration live in thermal_core.py (usable on its own)
from thermal_core import (CAL_REAL_LIMITS, CAL_WARN_ERROR, IMG_ROWS, IS_WIN, W,
                          Calibration, Grabber, Sampler, SourceError, decode,
                          list_devices, open_source, orient, spot)

MAX_PINS = 6
BAR_W = 84                       # width of the colour-scale strip
PANEL_W = 330                    # room kept for the control panel when choosing the zoom
RANGE_PRESETS = [("Room", 15, 35), ("Skin", 25, 40), ("Hot", 20, 120)]
MIN_SPAN = 0.5                   # smallest colour range in C (avoids amplifying noise)
RANGE_STEP = 1.0                 # C per key press when adjusting the range
WHEEL_STEP = 0.5                 # C per mouse-wheel notch on the colour scale
AVG_ALPHA = 0.25                 # weight of the newest frame when averaging
CAL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thermal_calibration.json")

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

HELP_LINES = [
    "q/Esc quit        ? help",
    "s     capture     r record video",
    "c/v   colours     m temp/camera colouring",
    "l     lock / unlock range",
    "g     type a range",
    "1 2   range bottom -/+1°C",
    "3 4   range top -/+1°C",
    "5 6   move range -/+1°C",
    "k     calibrate   [ ] offset -/+0.5°C",
    "a     averaging   o rotate   x mirror",
    "h     overlay on/off",
    "click pin spot    drag measure box",
    "right-click       clear spots/box",
    "wheel on colour scale: adjust range",
]



def parse_numbers(text):
    """Numbers in typed text; a comma counts as decimal point ("36,5")."""
    return [float(n.replace(",", ".")) for n in re.findall(r"-?\d+(?:[.,]\d+)?", text)]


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
    # Black outline from shifted copies: a thicker stroke would be wider than
    # the text on top of it in newer OpenCV versions.
    x, y = org
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (-1, 0), (1, 0), (0, -1), (0, 1)):
        put_text(img, text, (x + dx, y + dy), scale, (0, 0, 0), 1)
    put_text(img, text, org, scale, color, 1)


def marker(img, pt, color, text):
    x, y = pt
    cv2.drawMarker(img, (x, y), (0, 0, 0), cv2.MARKER_CROSS, 16, 3)
    cv2.drawMarker(img, (x, y), color, cv2.MARKER_CROSS, 14, 1)
    tw = text_width(text, 0.45)
    tx = min(x + 8, img.shape[1] - tw - 4)
    ty = max(y - 8, 15)
    label(img, text, (tx, ty), 0.45, color)


def colour_bar(height, lo, hi, cmap, locked):
    bar = np.zeros((height, BAR_W, 3), np.uint8)
    top, bottom = 24, height - 24
    grad = np.linspace(255, 0, bottom - top).astype(np.uint8)[:, None]
    strip = cv2.applyColorMap(np.repeat(grad, 16, axis=1), cmap)
    bar[top:bottom, 6:22] = strip
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = int(top + frac * (bottom - top - 1))
        cv2.line(bar, (22, y), (27, y), (200, 200, 200), 1)
        label(bar, fmt(hi - frac * (hi - lo)), (29, y + 4), 0.38)
    label(bar, "FIXED" if locked else "auto", (8, 16), 0.4,
          (0, 200, 255) if locked else (180, 180, 180))
    return bar


def help_box(img):
    x0, y0, lh = 12, 60, 20
    w = 340
    h = lh * len(HELP_LINES) + 14
    roi = img[y0:y0 + h, x0:x0 + w]
    roi[:] = (roi * 0.35).astype(np.uint8)
    for i, line in enumerate(HELP_LINES):
        label(img, line, (x0 + 10, y0 + 20 + i * lh), 0.45)


def unique_base(outdir):
    """outdir/thermal_<timestamp>, with a suffix if that name is already taken."""
    base = os.path.join(outdir, "thermal_" + time.strftime("%Y%m%d-%H%M%S"))
    cand, n = base, 1
    while any(f.startswith(os.path.basename(cand)) for f in os.listdir(outdir)):
        n += 1
        cand = f"{base}-{n}"
    return cand



# --------------------------------------------------------------------------
# The window: picture on the left, control panel on the right
# --------------------------------------------------------------------------
IDLE_STATUS = ("Hover: read a point.  Click: pin a spot.  Drag: measure a box.  "
               "Right-click: clear.")


class App:
    def __init__(self, root, args, grab, cal):
        self.root, self.args, self.grab, self.cal = root, args, grab, cal
        self.names = [n for n, _ in COLORMAPS]
        self.lock = tuple(sorted(args.range)) if args.range else None   # (lo, hi) or None = auto
        self.auto_range = [0.0, 1.0]     # the current frame's min/max
        self.rot, self.mirror, self.avg = 0, False, None
        self.show_help = False
        self.writer, self.writer_size, self.rec_path = None, None, None
        # mouse state; positions of spots/box are stored as fractions of the image
        self.pos, self.drag, self.pins, self.box = None, None, [], None
        self.disp = (1, 1)
        self.seq, self.last_frame = 0, time.monotonic()
        self.temps = self.canvas = self.clean = self.photo = None
        self.t_min = self.t_max = 0.0
        # recent camera readings of the calibration target: (time, camera C)
        self.sampler, self.sample_key = Sampler(), None
        self.message_until = 0.0
        self.closed = False
        self.build()
        if self.lock:
            self.set_lock(*self.lock)
        if not cal.points and not args.no_calibration:
            self.say("Readings are not calibrated yet and can be far off. "
                     "See Calibration below.", 12, "#b36b00")
        root.after(10, self.tick)

    # ---- layout -----------------------------------------------------------
    def build(self):
        root = self.root
        root.title("TC002C Duo thermal viewer")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.close)

        self.image = tk.Label(root, bd=0, highlightthickness=0, bg="black", cursor="crosshair")
        self.image.grid(row=0, column=0, sticky="nw")
        self.image.bind("<Motion>", self.on_motion)
        self.image.bind("<Leave>", lambda e: setattr(self, "pos", None))
        self.image.bind("<ButtonPress-1>", self.on_press)
        self.image.bind("<ButtonRelease-1>", self.on_release)
        self.image.bind("<ButtonPress-3>", self.on_right)
        self.image.bind("<MouseWheel>", self.on_wheel)

        panel = ttk.Frame(root, padding=10)
        panel.grid(row=0, column=1, sticky="ns")

        def section(title):
            f = ttk.LabelFrame(panel, text=title, padding=8)
            f.pack(fill="x", pady=(0, 8))
            return f

        # temperatures
        f = section("Temperature")
        self.read_var = tk.StringVar(value="Waiting for the camera ...")
        ttk.Label(f, textvariable=self.read_var, font=("Consolas", 11),
                  justify="left").pack(anchor="w")

        # capture / record
        f = section("Save")
        ttk.Button(f, text="Capture image + data  (S)", command=self.capture).pack(fill="x")
        self.rec_btn = ttk.Button(f, text="Record video  (R)", command=self.toggle_record)
        self.rec_btn.pack(fill="x", pady=(4, 0))

        # colour range
        f = section("Colour range (°C)")
        self.locked = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Lock range  (L)", variable=self.locked,
                        command=self.on_lock_toggle).pack(anchor="w")
        row = ttk.Frame(f)
        row.pack(fill="x", pady=4)
        self.lo_var, self.hi_var = tk.StringVar(), tk.StringVar()
        ttk.Label(row, text="Min").pack(side="left")
        self.lo_spin = ttk.Spinbox(row, from_=-40, to=600, increment=1, width=6,
                                   textvariable=self.lo_var, command=self.apply_range)
        self.lo_spin.pack(side="left", padx=(3, 8))
        ttk.Label(row, text="Max").pack(side="left")
        self.hi_spin = ttk.Spinbox(row, from_=-40, to=600, increment=1, width=6,
                                   textvariable=self.hi_var, command=self.apply_range)
        self.hi_spin.pack(side="left", padx=(3, 8))
        ttk.Button(row, text="Set", width=4, command=self.apply_range).pack(side="left")
        for w in (self.lo_spin, self.hi_spin):
            w.bind("<Return>", lambda e: self.apply_range())
        row = ttk.Frame(f)
        row.pack(fill="x")
        for name, lo, hi in RANGE_PRESETS:
            ttk.Button(row, text=f"{name} {lo}-{hi}", width=11,
                       command=lambda lo=lo, hi=hi: self.set_lock(lo, hi)
                       ).pack(side="left", expand=True, fill="x", padx=1)
        ttk.Label(f, text="Unlocked: follows the coldest and hottest point in view.",
                  foreground="#666", wraplength=250, justify="left").pack(anchor="w", pady=(4, 0))

        # colours
        f = section("Colours")
        row = ttk.Frame(f)
        row.pack(fill="x")
        start = next(n for n in self.names if n.lower() == self.args.colormap.lower())
        self.palette = tk.StringVar(value=start)
        ttk.Button(row, text="<", width=3, command=lambda: self.cycle_palette(-1)).pack(side="left")
        cb = ttk.Combobox(row, textvariable=self.palette, values=self.names,
                          state="readonly", width=12)
        cb.pack(side="left", padx=4, expand=True, fill="x")
        cb.bind("<<ComboboxSelected>>", lambda e: self.root.focus_set())
        ttk.Button(row, text=">", width=3, command=lambda: self.cycle_palette(1)).pack(side="left")
        self.use_camera = tk.BooleanVar(value=self.args.mode == "camera")
        ttk.Checkbutton(f, text="Camera's own image, no temperature colours  (M)",
                        variable=self.use_camera).pack(anchor="w", pady=(4, 0))

        # calibration
        f = section("Calibration")
        self.cal_var = tk.StringVar()
        ttk.Label(f, textvariable=self.cal_var, wraplength=250, justify="left").pack(anchor="w")
        ttk.Label(f, text="Aim the centre cross at something of known temperature "
                          "(or drag a box over it), hold still, and type its real "
                          "temperature:", foreground="#666", wraplength=250,
                  justify="left").pack(anchor="w", pady=(4, 2))
        self.live_var = tk.StringVar()
        ttk.Label(f, textvariable=self.live_var, wraplength=250,
                  justify="left").pack(anchor="w", pady=(0, 2))
        row = ttk.Frame(f)
        row.pack(fill="x")
        self.cal_entry = ttk.Entry(row, width=8)
        self.cal_entry.pack(side="left")
        self.cal_entry.bind("<Return>", lambda e: self.calibrate())
        ttk.Label(row, text="°C").pack(side="left", padx=(3, 8))
        ttk.Button(row, text="Calibrate", command=self.calibrate).pack(side="left")
        # the points measured so far, and how far each lies from the fit
        mono = ("Consolas", 9)
        ttk.Label(f, text=" camera     real   error", font=mono,
                  foreground="#666").pack(anchor="w", pady=(6, 0))
        row = ttk.Frame(f)
        row.pack(fill="x")
        self.cal_list = tk.Listbox(row, height=3, width=26, font=mono, activestyle="none",
                                   exportselection=False)
        self.cal_list.pack(side="left", fill="x", expand=True)
        sb = ttk.Scrollbar(row, orient="vertical", command=self.cal_list.yview)
        sb.pack(side="left", fill="y")
        self.cal_list.configure(yscrollcommand=sb.set)
        self.cal_list.bind("<Delete>", lambda e: self.remove_point())
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(4, 0))
        ttk.Button(row, text="Remove point", command=self.remove_point).pack(side="left")
        ttk.Button(row, text="-0.5", width=5, command=lambda: self.nudge(-0.5)).pack(side="left", padx=(4, 0))
        ttk.Button(row, text="+0.5", width=5, command=lambda: self.nudge(+0.5)).pack(side="left", padx=4)
        ttk.Button(row, text="Reset", width=6, command=self.reset_cal).pack(side="left")

        # view
        f = section("View")
        self.overlay = tk.BooleanVar(value=True)
        self.averaging = tk.BooleanVar(value=False)
        ttk.Checkbutton(f, text="Show readings on the picture  (H)",
                        variable=self.overlay).pack(anchor="w")
        ttk.Checkbutton(f, text="Averaging, less noise  (A)", variable=self.averaging,
                        command=lambda: setattr(self, "avg", None)).pack(anchor="w")
        row = ttk.Frame(f)
        row.pack(fill="x", pady=(4, 0))
        ttk.Button(row, text="Rotate", command=self.rotate).pack(side="left", expand=True, fill="x")
        ttk.Button(row, text="Mirror", command=self.flip).pack(side="left", expand=True, fill="x", padx=4)
        ttk.Button(row, text="Keys ?", command=self.toggle_help).pack(side="left", expand=True, fill="x")

        self.status = tk.Label(panel, text=IDLE_STATUS, fg="#444", wraplength=270,
                               justify="left", anchor="w")
        self.status.pack(fill="x")

        root.bind("<Key>", self.on_key)
        self.refresh_cal()

    # ---- small helpers ----------------------------------------------------
    def say(self, text, seconds=4.0, color="#0a6b0a"):
        print(text)
        self.status.configure(text=text, fg=color)
        self.message_until = time.monotonic() + seconds

    def refresh_cal(self):
        self.cal_var.set(self.cal.describe())
        self.cal_list.delete(0, "end")
        for p, err in zip(self.cal.points, self.cal.errors()):
            err = round(err, 1) + 0.0          # + 0.0 turns -0.0 into 0.0
            self.cal_list.insert("end", f"{p['camera']:7.1f}  {p['real']:7.1f}  {err:+6.1f}")
            if abs(err) > CAL_WARN_ERROR:
                self.cal_list.itemconfigure("end", foreground="#b00020")

    def cmap(self):
        return COLORMAPS[self.names.index(self.palette.get())][1]

    def cycle_palette(self, step):
        i = (self.names.index(self.palette.get()) + step) % len(self.names)
        self.palette.set(self.names[i])

    # ---- colour range -----------------------------------------------------
    def set_lock(self, lo, hi):
        lo, hi = sorted((float(lo), float(hi)))
        hi = max(hi, lo + MIN_SPAN)
        self.lock = (round(lo, 2), round(hi, 2))
        self.locked.set(True)
        self.show_range(*self.lock)

    def show_range(self, lo, hi):
        for var, v in ((self.lo_var, lo), (self.hi_var, hi)):
            s = f"{v:.1f}"
            if var.get() != s:
                var.set(s)

    def on_lock_toggle(self):
        if self.locked.get():
            self.set_lock(round(self.auto_range[0], 1), round(self.auto_range[1], 1))
        else:
            self.lock = None

    def apply_range(self):
        lo, hi = parse_numbers(self.lo_var.get()), parse_numbers(self.hi_var.get())
        if len(lo) != 1 or len(hi) != 1 or lo[0] == hi[0]:
            self.say("Type two different temperatures for Min and Max.", 4, "#b00020")
            return
        self.set_lock(lo[0], hi[0])
        self.say(f"Range locked to {self.lock[0]:.1f} .. {self.lock[1]:.1f} °C")

    def adjust_range(self, d_lo, d_hi):
        """Move the bottom/top of the colour range; this locks it."""
        lo, hi = self.lock or self.auto_range
        lo, hi = lo + d_lo, hi + d_hi
        if hi - lo < MIN_SPAN:          # the moving end stops MIN_SPAN short of the other
            if d_lo:
                lo = hi - MIN_SPAN
            else:
                hi = lo + MIN_SPAN
        self.set_lock(lo, hi)

    # ---- calibration ------------------------------------------------------
    def calibrate(self):
        nums = parse_numbers(self.cal_entry.get())
        if len(nums) != 1:
            self.say("Type the real temperature of the thing under the centre cross.",
                     5, "#b00020")
            return
        real = nums[0]
        if not CAL_REAL_LIMITS[0] <= real <= CAL_REAL_LIMITS[1]:
            self.say(f"{real:g} °C is not a believable temperature.", 5, "#b00020")
            return
        if not self.sampler.ready:
            self.say("Hold the camera still for a second, then press Calibrate again.",
                     5, "#b36b00")
            return
        camera, noise = self.sampler.mean, self.sampler.noise
        if not self.sampler.steady:
            self.say(f"The reading is still changing (±{noise:.1f} °C). Keep the camera "
                     "and the object still, then press Calibrate again.", 6, "#b36b00")
            return
        self.cal.add(camera, real, noise)
        self.cal_entry.delete(0, "end")
        self.root.focus_set()
        self.refresh_cal()
        errors = [abs(e) for e in self.cal.errors()]
        if self.cal.note:
            self.say(f"Point saved. {self.cal.note}", 8, "#b36b00")
        elif max(errors) > CAL_WARN_ERROR:
            self.say(f"Point saved, but the points do not lie on one line (worst is "
                     f"{max(errors):.1f} °C off, red in the list). Measure that one again "
                     "or remove it.", 10, "#b36b00")
        else:
            self.say(f"Calibrated: {self.cal.describe()}")

    def remove_point(self):
        sel = self.cal_list.curselection()
        if not sel:
            self.say("Click a point in the list first.", 4, "#b36b00")
            return
        self.cal.remove(sel[0])
        self.refresh_cal()
        self.say(f"Point removed. {self.cal.describe()}")

    def box_cells(self, sh, sw):
        """Rows r0:r1 and columns c0:c1 of the measuring box in a sh x sw array."""
        u0, v0, u1, v1 = self.box
        r0, c0 = int(v0 * sh), int(u0 * sw)
        return r0, max(r0 + 1, math.ceil(v1 * sh)), c0, max(c0 + 1, math.ceil(u1 * sw))

    def sample_target(self, cam):
        """Remember the newest camera reading of the calibration target: the
        measuring box if there is one, otherwise the 5x5 pixels under the centre
        cross. `cam` is the newest frame's camera temperatures, as displayed."""
        box = self.box_cells(*cam.shape) if self.box else None
        key = (self.box, self.rot, self.mirror)
        if key != self.sample_key:          # a new target: start averaging afresh
            self.sample_key = key
            self.sampler.clear()
        self.sampler.add(spot(cam, box))
        s = self.sampler
        self.live_var.set(f"{'Box' if self.box else 'Centre'}: camera says "
                          f"{s.mean:.1f} °C ({'steady' if s.steady else 'wait ...'})")

    def nudge(self, d):
        self.cal.nudge(d)
        self.refresh_cal()

    def reset_cal(self):
        if messagebox.askyesno("Calibration", "Forget the calibration and show the "
                                              "camera's own values again?"):
            self.cal.reset()
            self.refresh_cal()
            self.say("Calibration cleared.", 4, "#b36b00")

    # ---- view -------------------------------------------------------------
    def rotate(self):
        self.rot = (self.rot + 1) % 4
        self.pins, self.box, self.drag = [], None, None

    def flip(self):
        self.mirror = not self.mirror
        self.pins, self.box, self.drag = [], None, None

    def toggle_help(self):
        self.show_help = not self.show_help
        if self.show_help:
            self.overlay.set(True)

    # ---- saving -----------------------------------------------------------
    def capture(self):
        if self.temps is None:
            return
        base = unique_base(self.args.outdir)
        cv2.imwrite(base + ".png", self.canvas)
        cv2.imwrite(base + "_clean.png", self.clean)
        np.savetxt(base + "_celsius.csv", self.temps, fmt="%.2f", delimiter=",")
        np.save(base + "_celsius.npy", self.temps)
        # what was done to the camera's values, so the data can be traced or redone
        meta = {"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "formula": "celsius = gain * camera + offset + extra_offset + run_offset",
                "calibration": self.cal.as_dict(), "run_offset": self.args.offset,
                "averaging": bool(self.averaging.get()),
                "rotation_deg": self.rot * 90, "mirror": self.mirror,
                "min": self.t_min, "max": self.t_max, "mean": float(self.temps.mean())}
        with open(base + "_info.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        self.say(f"Captured {os.path.basename(base)}  (.png, _clean.png, _celsius.csv, "
                 f"_celsius.npy, _info.json) in {os.path.abspath(self.args.outdir)}", 6)

    def toggle_record(self):
        if self.writer is None:
            if self.canvas is None:
                return
            self.rec_path = unique_base(self.args.outdir) + ".mp4"
            self.writer_size = (self.canvas.shape[1], self.canvas.shape[0])
            rate = self.grab.fps if self.grab.fps > 1 else float(self.args.fps or 25)
            writer = cv2.VideoWriter(self.rec_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                     rate, self.writer_size)
            if not writer.isOpened():
                self.say("Could not start recording.", 4, "#b00020")
                return
            self.writer = writer
            self.rec_btn.configure(text="Stop recording  (R)")
            self.say(f"Recording to {os.path.basename(self.rec_path)}")
        else:
            self.writer.release()
            self.writer = None
            self.rec_btn.configure(text="Record video  (R)")
            self.say(f"Saved {os.path.basename(self.rec_path)}")

    # ---- mouse and keys ---------------------------------------------------
    def clamp(self, e):
        w, h = self.disp
        return min(max(e.x, 0), w - 1), min(max(e.y, 0), h - 1)

    def on_motion(self, e):
        self.pos = (e.x, e.y)
        if self.drag:
            self.drag[1] = self.clamp(e)

    def on_press(self, e):
        self.root.focus_set()
        w, h = self.disp
        if e.x < w and e.y < h:
            self.drag = [(e.x, e.y), (e.x, e.y)]

    def on_release(self, e):
        if not self.drag:
            return
        w, h = self.disp
        (x0, y0), _ = self.drag
        cx, cy = self.clamp(e)
        self.drag = None
        if abs(cx - x0) < 6 and abs(cy - y0) < 6:
            self.pins = (self.pins + [(x0 / w, y0 / h)])[-MAX_PINS:]
        else:
            self.box = (min(x0, cx) / w, min(y0, cy) / h, max(x0, cx) / w, max(y0, cy) / h)

    def on_right(self, e):
        self.pins, self.box = [], None

    def on_wheel(self, e):
        w, h = self.disp
        if e.x >= w and not self.use_camera.get():      # over the colour scale
            step = WHEEL_STEP if e.delta > 0 else -WHEEL_STEP
            if e.y < h / 2:
                self.adjust_range(0, step)
            else:
                self.adjust_range(step, 0)

    def on_key(self, e):
        typing = isinstance(self.root.focus_get(), (tk.Entry, ttk.Entry))
        if e.keysym == "Escape":
            if typing:
                self.root.focus_set()
            else:
                self.close()
            return
        if typing:
            return
        actions = {
            "q": self.close, "s": self.capture, "r": self.toggle_record,
            "c": lambda: self.cycle_palette(1), "v": lambda: self.cycle_palette(-1),
            "m": lambda: self.use_camera.set(not self.use_camera.get()),
            "l": lambda: (self.locked.set(not self.locked.get()), self.on_lock_toggle()),
            "g": lambda: (self.lo_spin.focus_set(), self.lo_spin.selection_range(0, "end")),
            "k": self.cal_entry.focus_set,
            "1": lambda: self.adjust_range(-RANGE_STEP, 0),
            "2": lambda: self.adjust_range(+RANGE_STEP, 0),
            "3": lambda: self.adjust_range(0, -RANGE_STEP),
            "4": lambda: self.adjust_range(0, +RANGE_STEP),
            "5": lambda: self.adjust_range(-RANGE_STEP, -RANGE_STEP),
            "6": lambda: self.adjust_range(+RANGE_STEP, +RANGE_STEP),
            "[": lambda: self.nudge(-0.5), "]": lambda: self.nudge(+0.5),
            "a": lambda: (self.averaging.set(not self.averaging.get()),
                          setattr(self, "avg", None)),
            "o": self.rotate, "x": self.flip,
            "h": lambda: self.overlay.set(not self.overlay.get()),
            "?": self.toggle_help,
        }
        act = actions.get(e.char.lower() if e.char else "")
        if act:
            act()
            return "break"

    # ---- frame loop -------------------------------------------------------
    def tick(self):
        if self.closed:
            return
        try:
            got = self.grab.poll(self.seq)
        except RuntimeError as e:
            self.fail(str(e))
            return
        if got is None:
            if time.monotonic() - self.last_frame > (8.0 if self.seq == 0 else 3.0):
                self.fail("No frame from the camera (is it still plugged in?).")
                return
            self.root.after(5, self.tick)
            return
        raw, self.seq = got
        self.last_frame = time.monotonic()
        self.render(raw)
        self.root.after(5, self.tick)

    def fail(self, text):
        print(f"Error: {text}")
        self.status.configure(text=text, fg="#b00020")
        self.message_until = float("inf")
        messagebox.showerror("Thermal camera", text)

    def render(self, raw):
        image, cam_temps = decode(raw)
        # calibration samples come from the unsmoothed frame, so their spread is honest
        self.sample_target(orient(cam_temps, self.rot, self.mirror))
        if self.averaging.get():
            self.avg = (cam_temps if self.avg is None
                        else self.avg + AVG_ALPHA * (cam_temps - self.avg))
            cam_temps = self.avg
        temps = orient(self.cal.apply(cam_temps) + self.args.offset, self.rot, self.mirror)
        image = orient(image, self.rot, self.mirror)

        zoom = self.args.zoom
        sh, sw = temps.shape
        disp_w, disp_h = int(image.shape[1] * zoom), int(image.shape[0] * zoom)
        self.disp = (disp_w, disp_h)
        to_disp = lambda r, c: (int((c + 0.5) * disp_w / sw), int((r + 0.5) * disp_h / sh))
        t_max, t_min = float(temps.max()), float(temps.min())
        self.auto_range[:] = [t_min, t_max]
        mr, mc = sh // 2, sw // 2
        centre = float(temps[mr - 2:mr + 3, mc - 2:mc + 3].mean())
        cmap = self.cmap()
        use_camera = self.use_camera.get()

        # colourised, upscaled image
        lo, hi = self.lock or (t_min, t_max)
        if hi - lo < MIN_SPAN:
            mid = (hi + lo) / 2
            lo, hi = mid - MIN_SPAN / 2, mid + MIN_SPAN / 2
        if use_camera:
            gray = cv2.resize(image, (disp_w, disp_h), interpolation=cv2.INTER_CUBIC)
        else:
            big = cv2.resize(temps, (disp_w, disp_h), interpolation=cv2.INTER_CUBIC)
            gray = np.clip((big - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
        view = cv2.applyColorMap(gray, cmap)
        clean = view.copy()

        if self.overlay.get():
            # hottest and coldest spots, and the centre cross
            hr, hc = np.unravel_index(np.argmax(temps), temps.shape)
            cr, cc = np.unravel_index(np.argmin(temps), temps.shape)
            marker(view, to_disp(hr, hc), (0, 0, 255), fmt(t_max))
            marker(view, to_disp(cr, cc), (255, 128, 0), fmt(t_min))
            marker(view, (disp_w // 2, disp_h // 2), (255, 255, 255), fmt(centre))

            # pinned spots
            for i, (u, v) in enumerate(self.pins, 1):
                r, c = min(int(v * sh), sh - 1), min(int(u * sw), sw - 1)
                marker(view, (int(u * disp_w), int(v * disp_h)), (0, 255, 0),
                       f"{i}: {fmt(temps[r, c])}")

            # measuring box
            if self.box:
                u0, v0, u1, v1 = self.box
                r0, r1, c0, c1 = self.box_cells(sh, sw)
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
                label(view, text, (p0[0] + 2, min(ty, disp_h - 6)), 0.42, (0, 255, 0))

            # box being dragged
            if self.drag:
                cv2.rectangle(view, self.drag[0], self.drag[1], (0, 255, 0), 1)

            # temperature under the mouse
            if self.pos is not None and self.drag is None:
                mx, my = self.pos
                if 0 <= mx < disp_w and 0 <= my < disp_h:
                    r = min(int(my * sh / disp_h), sh - 1)
                    c = min(int(mx * sw / disp_w), sw - 1)
                    marker(view, (mx, my), (0, 255, 255), fmt(temps[r, c]))

            label(view, f"Max {fmt(t_max)}  Min {fmt(t_min)}  "
                        f"Avg {fmt(float(temps.mean()))}", (10, 20))
            if self.show_help:
                help_box(view)

        canvas = view
        if not use_camera:
            bar = colour_bar(disp_h, lo, hi, cmap, self.lock is not None)
            canvas = np.hstack([view, bar])
        self.temps, self.canvas, self.clean = temps, canvas, clean
        self.t_min, self.t_max = t_min, t_max

        shown = canvas
        if self.writer is not None:
            frame = canvas
            if (frame.shape[1], frame.shape[0]) != self.writer_size:
                frame = cv2.resize(frame, self.writer_size)
            self.writer.write(frame)
            shown = canvas.copy()
            cv2.circle(shown, (disp_w - 18, 18), 7, (0, 0, 255), -1)
            label(shown, "REC", (disp_w - 58, 23), 0.45, (0, 0, 255))

        # hand the picture to Tk as a PPM image (no extra library needed)
        rgb = cv2.cvtColor(shown, cv2.COLOR_BGR2RGB)
        data = b"P6 %d %d 255\n" % (rgb.shape[1], rgb.shape[0]) + rgb.tobytes()
        self.photo = tk.PhotoImage(data=data, format="PPM")
        self.image.configure(image=self.photo)

        # panel
        self.read_var.set(f"Centre  {centre:6.1f} °C\n"
                          f"Max     {t_max:6.1f} °C\n"
                          f"Min     {t_min:6.1f} °C\n"
                          f"Average {float(temps.mean()):6.1f} °C\n"
                          f"{self.grab.fps:.0f} frames per second")
        if self.lock is None:
            if self.locked.get():
                self.locked.set(False)
            if self.root.focus_get() not in (self.lo_spin, self.hi_spin):
                self.show_range(t_min, t_max)
        if self.message_until and time.monotonic() > self.message_until:
            self.status.configure(text=IDLE_STATUS, fg="#444")
            self.message_until = 0.0

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.writer is not None:
            self.writer.release()
            print(f"Saved {self.rec_path}")
        self.grab.stop()
        try:
            self.root.destroy()
        except tk.TclError:
            pass


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Topdon TC002C Duo thermal viewer")
    p.add_argument("--device", default=None,
                   help="camera index, 'auto' (find the thermal camera; default on "
                        "Windows/Linux), or on Windows with ffmpeg a DirectShow name")
    p.add_argument("--list-devices", action="store_true", help="list cameras and exit")
    p.add_argument("--fps", default=None,
                   help="frame rate to request (default: 25; the camera's own on Windows+ffmpeg)")
    p.add_argument("--zoom", type=float, default=None,
                   help="picture scale factor (default: as large as fits the screen, up to 2)")
    p.add_argument("--backend", choices=["auto", "ffmpeg", "opencv"], default="auto")
    p.add_argument("--mode", choices=["temp", "camera"], default="temp",
                   help="colour by measured temperature (default) or use the camera's own image")
    p.add_argument("--colormap", default="Inferno",
                   help="starting colormap: " + ", ".join(n for n, _ in COLORMAPS))
    p.add_argument("--range", nargs=2, type=float, metavar=("LO", "HI"),
                   help="lock the colour range to LO..HI degrees C")
    p.add_argument("--offset", type=float, default=0.0,
                   help="extra temperature offset in C for this run (not saved)")
    p.add_argument("--no-calibration", action="store_true",
                   help="show the camera's uncorrected values")
    p.add_argument("--outdir", default=".", help="folder for snapshots and recordings")
    p.add_argument("--demo", action="store_true", help="synthetic frames, no camera needed")
    args = p.parse_args()

    if args.list_devices:
        try:
            list_devices()
        except SourceError as e:
            sys.exit(f"Error: {e}")
        return

    if args.colormap.lower() not in [n.lower() for n, _ in COLORMAPS]:
        p.error(f"unknown colormap {args.colormap!r}")

    cal = Calibration(None if args.no_calibration else CAL_FILE)

    if IS_WIN:                    # sharp text and a 1:1 picture on scaled displays
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    root.withdraw()

    print("Looking for the thermal camera ...")
    try:
        src = open_source(args.device, args.backend, args.fps, args.demo)
    except SourceError as e:
        print(f"Error: {e}")
        messagebox.showerror("Thermal camera not found", str(e))
        sys.exit(1)

    if args.zoom is None:         # as large as fits next to the panel, in steps of 0.25
        fit = min(2.0, (root.winfo_screenwidth() - BAR_W - PANEL_W) / W,
                  (root.winfo_screenheight() - 140) / (IMG_ROWS[1] - IMG_ROWS[0]))
        args.zoom = max(1.0, math.floor(fit * 4) / 4)
    os.makedirs(args.outdir, exist_ok=True)

    app = App(root, args, Grabber(src), cal)
    root.deiconify()
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__ == "__main__":
    main()

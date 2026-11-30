import asyncio
import time
import traceback
from functools import lru_cache

import cv2
import ipywidgets as w
import numpy as np
from IPython.display import display

from kalman import CAMERA_VARIANCES
from nav import create_costmap

PROX_AT_CONTACT = 5739.9
PROX_PER_MM = 33.947
PROX_RANGE_MM = 150
SENSORS = [(62, 45, 40), (73, 25, 18), (78, 0, 0), (73, -25, -18), (62, -45, -40)]

CAMERA_NOISE = np.diag(CAMERA_VARIANCES)
CONFIDENCE_95 = 5.991
ELLIPSE_SCALE = 20
PLOT_SIZE = (1600, 220)
PLOT_PAD = 45
MIN_PLOT_SPAN_S = 10

OBSTACLE = (120, 110, 100)
MARGIN_LINE = (40, 190, 250)
GLOBAL_PATH = (170, 50, 140)
FOLLOWING = (180, 100, 255)
AVOIDING = (235, 120, 20)
GOAL = (60, 40, 230)
VISION = (60, 180, 40)
FUSED = (107, 121, 0)
WHEELS_ONLY = (0, 140, 255)
HIDDEN = (215, 235, 255)
SENSOR = (220, 210, 40)
TEXT = (40, 40, 40)

LAYERS = {
    "Obstacles": [("Obstacles", OBSTACLE)],
    "Margin": [("Margin", MARGIN_LINE)],
    "Global path": [("Global path", GLOBAL_PATH)],
    "Trail": [("Trail: path following", FOLLOWING), ("local avoidance", AVOIDING)],
    "Goal": [("Goal", GOAL)],
    "Vision": [("Vision (dashed: last fix)", VISION)],
    "Kalman": [(f"Kalman 95% &times;{ELLIPSE_SCALE}: camera + wheels", FUSED), ("wheels only", WHEELS_ONLY)],
    "Sensors": [("Sensors", SENSOR)],
    "Info": [("Info", TEXT)],
}
BUTTONS = [("Go to target", "play", "success"), ("Stop", "stop", "danger"), ("Scan map", "refresh", "info"),
           ("Clear", "eraser", "warning"), ("Quit", "power-off", "")]
BADGES = {"IDLE": "#78909c", "STOPPED": "#78909c", "DONE": "#2e7d32", "NO PATH": "#c62828",
          "ROBOT NOT DETECTED": "#c62828", "MAP NOT DETECTED": "#c62828"}


def prox_to_mm(prox):
    return np.clip((PROX_AT_CONTACT - np.asarray(prox, float)) / PROX_PER_MM, 0, PROX_RANGE_MM)


def html_color(bgr):
    return "#%02x%02x%02x" % bgr[::-1]


def dot(color):
    return f"<b style='color:{html_color(color)}'>&#9679;</b>"


@lru_cache
def solid(shape, color):
    return np.full((*shape, 3), color, np.uint8)


def blend(img, mask, paint, alpha):
    cv2.copyTo(cv2.addWeighted(img, 1 - alpha, paint, alpha, 0), mask, img)


def jpeg(img):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def grid_to_mask(arena, cells):
    return cv2.resize(np.flipud(cells).astype(np.uint8), arena.shape, interpolation=cv2.INTER_NEAREST)


def square(img):
    top = (img.shape[0] - img.shape[1]) // 2
    return img[top:top + img.shape[1]]


def fit(img, width):
    return cv2.resize(img, (width, img.shape[0] * width // img.shape[1]))


def write(img, text, origin, color=TEXT, size=0.6):
    cv2.putText(img, text, origin, cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def caption(img, lines):
    height = 24 * len(lines) + 12
    img[:height, :470] = (img[:height, :470] * 0.35).astype(np.uint8)
    for i, line in enumerate(lines):
        write(img, line, (12, 28 + 24 * i), (255, 255, 255), 0.58)
    return img


def panel(title, image):
    return w.VBox([w.HTML(f"<b>{title}</b>"), image], layout=w.Layout(width="50%"))


def record(runs, key, item):
    if not runs or runs[-1][0] != key:
        runs.append((key, runs[-1][1][-1:] if runs else []))
    runs[-1][1].append(item)


def ellipse(covariance, scale):
    values, vectors = np.linalg.eigh(covariance[:2, :2])
    minor, major = np.maximum(np.sqrt(CONFIDENCE_95 * np.maximum(values, 0)) * ELLIPSE_SCALE * scale, 1).astype(int)
    return (int(major), int(minor)), -np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))


class Gui:

    def __init__(self):
        self.camera, self.map, self.plot = (w.Image(format="jpeg", layout=w.Layout(width="100%")) for _ in range(3))
        self.status, self.log = w.HTML(), w.Output()
        self.buttons = [w.Button(description=d, icon=i, button_style=s) for d, i, s in BUTTONS]
        self.layers = {name: w.Checkbox(value=True, indent=False, layout=w.Layout(width="auto"),
                                        description=" ".join(f"{dot(color)} {label}" for label, color in items),
                                        description_allow_html=True) for name, items in LAYERS.items()}
        for button in self.buttons:
            button.on_click(self.click)
        self.command, self.running, self.fps = None, True, 0.0
        self.trail, self.history, self.last_fix, self.last_seen = [], [], None, None
        self.static_of = self.obstacles = self.margin = None
        display(w.VBox([w.HTML("<h3 style='margin:0'>Thymio navigation</h3>"),
                        w.HBox([*self.buttons, self.status], layout=w.Layout(align_items="center")),
                        w.HBox([panel("Camera", self.camera), panel("Detected map", self.map)]),
                        w.HBox(list(self.layers.values()), layout=w.Layout(flex_flow="row wrap")),
                        w.HTML("<b>Kalman filter</b>"), self.plot, self.log]))

    def click(self, button):
        self.command = button.description
        self.running &= button.description != "Quit"
        if button.description in ("Go to target", "Clear"):
            self.trail, self.history = [], []

    def pop(self):
        command, self.command = self.command, None
        return command

    def run(self, step, on_quit):
        self.task = asyncio.ensure_future(self.loop(step, on_quit))

    async def loop(self, step, on_quit):
        last = time.monotonic()
        try:
            while self.running:
                await asyncio.sleep(0.01)
                now = time.monotonic()
                step(now - last)
                self.fps, last = 0.9 * self.fps + 0.1 / max(now - last, 1e-3), now
        except Exception:
            with self.log:
                traceback.print_exc()
        finally:
            on_quit()
            self.badge("STOPPED", "")

    def badge(self, state, details, avoiding=False):
        color = BADGES.get(state, html_color(AVOIDING if avoiding else FOLLOWING))
        self.status.value = (f"<span style='background:{color};color:white;padding:4px 12px;border-radius:12px;"
                             f"font-weight:600;margin-left:12px'>{state}</span>&nbsp;&nbsp;{details}")

    def on(self, layer):
        return self.layers[layer].value

    def static_layers(self, arena):
        if self.static_of is not arena.grid:
            forbidden = grid_to_mask(arena, ~np.isfinite(create_costmap(arena.grid)))
            self.static_of, self.obstacles = arena.grid, grid_to_mask(arena, arena.grid)
            self.margin = cv2.findContours(forbidden, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        return self.obstacles, self.margin

    def show(self, arena, frame, z=None, ekf=None, navigator=None, goal=None, prox=None):
        if arena.grid is None:
            self.camera.value = jpeg(caption(fit(square(frame), arena.shape[0]), ["Map not detected: show the four corner markers"]))
            self.map.value = jpeg(solid(arena.shape[::-1], (255, 255, 255)))
            return self.badge("MAP NOT DETECTED", "")
        now = time.monotonic()
        avoiding = navigator is not None and navigator.avoiding
        if z is not None:
            self.last_fix, self.last_seen = z, now
        if ekf is not None:
            record(self.trail, avoiding, arena.to_px(ekf.pose))
            record(self.history, z is not None, (now, np.sqrt(np.linalg.eigvalsh(ekf.covariance[:2, :2])[1])))
        state = "ROBOT NOT DETECTED" if ekf is None else navigator.state if navigator else "IDLE"
        views = [arena.warp(frame), solid(arena.shape[::-1], (255, 255, 255)).copy()]
        for view in views:
            self.draw(view, arena, z, ekf, navigator, goal, prox)
        camera = frame.copy()
        cv2.warpPerspective(views[0], arena.homography, frame.shape[1::-1], camera, cv2.WARP_INVERSE_MAP,
                            cv2.BORDER_TRANSPARENT)
        cv2.polylines(camera, [arena.corners.astype(np.int32)], True, VISION, 2, cv2.LINE_AA)
        camera = fit(square(camera), arena.shape[0])
        if ekf is not None and self.on("Info"):
            (x, y, theta), (sx, sy, st) = ekf.pose, np.sqrt(np.diag(ekf.covariance))
            seen = "measuring" if z is not None else f"hidden for {now - self.last_seen:4.1f} s: wheels only"
            caption(camera, [state, f"Kalman  x {x:6.1f} mm   y {y:6.1f} mm   theta {np.degrees(theta):6.1f} deg",
                             f"sigma   x {sx:5.2f} mm  y {sy:5.2f} mm  theta {np.degrees(st):5.2f} deg",
                             f"camera  {seen}   {self.fps:4.1f} fps"])
        self.camera.value, self.map.value, self.plot.value = jpeg(camera), jpeg(views[1]), jpeg(self.draw_history())
        self.badge(state, f"camera {'&#10003;' if z is not None else '&#10007;'} &nbsp; "
                          f"goal {'&#10003;' if goal is not None else '&#10007;'} &nbsp; {self.fps:.0f} fps", avoiding)

    def draw(self, img, arena, z, ekf, navigator, goal, prox):
        px = arena.to_px
        obstacles, margin = self.static_layers(arena)
        if self.on("Obstacles"):
            blend(img, obstacles, solid(img.shape[:2], OBSTACLE), 0.55)
        if self.on("Margin"):
            cv2.drawContours(img, margin, -1, MARGIN_LINE, 2, cv2.LINE_AA)
        if navigator is not None and navigator.path and self.on("Global path"):
            cv2.polylines(img, [np.array([px(p) for p in navigator.path])], False, GLOBAL_PATH, 2, cv2.LINE_AA)
        if self.on("Trail"):
            for avoiding, points in self.trail:
                cv2.polylines(img, [np.array(points)], False, AVOIDING if avoiding else FOLLOWING, 3, cv2.LINE_AA)
        if goal is not None and self.on("Goal"):
            cv2.drawMarker(img, px(goal), GOAL, cv2.MARKER_STAR, 30, 3, cv2.LINE_AA)
        if ekf is not None and prox is not None and self.on("Sensors"):
            self.draw_sensors(img, arena, ekf.pose, prox_to_mm(prox[:5]))
        if self.last_fix is not None and self.on("Vision"):
            self.draw_vision(img, arena, live=z is not None)
        if ekf is not None and self.on("Kalman"):
            self.draw_kalman(img, arena, ekf, FUSED if z is not None else WHEELS_ONLY)

    def draw_pose(self, img, arena, pose, color, radius):
        tip = pose[:2] + 50 * np.array([np.cos(pose[2]), np.sin(pose[2])])
        cv2.arrowedLine(img, arena.to_px(pose), arena.to_px(tip), color, 2, cv2.LINE_AA, tipLength=0.3)
        cv2.circle(img, arena.to_px(pose), radius, color, -1, cv2.LINE_AA)
        cv2.circle(img, arena.to_px(pose), radius, (255, 255, 255), 1, cv2.LINE_AA)

    def draw_vision(self, img, arena, live):
        axes, angle = ellipse(CAMERA_NOISE, arena.scale)
        outline = cv2.ellipse2Poly(arena.to_px(self.last_fix), axes, int(angle), 0, 360, 10)
        if live:
            cv2.polylines(img, [outline], True, VISION, 2, cv2.LINE_AA)
        else:
            cv2.polylines(img, [outline[i:i + 2] for i in range(0, len(outline) - 1, 2)], False, VISION, 2,
                          cv2.LINE_AA)
        self.draw_pose(img, arena, self.last_fix, VISION, 4)

    def draw_kalman(self, img, arena, ekf, color):
        axes, angle = ellipse(ekf.covariance, arena.scale)
        center, heading = arena.to_px(ekf.pose), -np.degrees(ekf.pose[2])
        spread = min(2 * np.degrees(np.sqrt(ekf.covariance[2, 2])) * ELLIPSE_SCALE, 180)
        reach = axes[0] + int(40 * arena.scale)
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1)
        cv2.ellipse(mask, center, (reach, reach), heading, -spread, spread, 255, -1)
        blend(img, mask, solid(img.shape[:2], color), 0.3)
        cv2.ellipse(img, center, axes, angle, 0, 360, color, 2, cv2.LINE_AA)
        self.draw_pose(img, arena, ekf.pose, color, 6)

    def draw_sensors(self, img, arena, pose, dists):
        x, y, theta = pose
        c, s = np.cos(theta), np.sin(theta)
        for (sx, sy, angle), dist in zip(SENSORS, dists):
            if dist < PROX_RANGE_MM:
                origin = np.array([x + sx * c - sy * s, y + sx * s + sy * c])
                ray = theta + np.radians(angle)
                hit = origin + dist * np.array([np.cos(ray), np.sin(ray)])
                cv2.line(img, arena.to_px(origin), arena.to_px(hit), SENSOR, 2, cv2.LINE_AA)
                cv2.circle(img, arena.to_px(hit), 4, SENSOR, -1, cv2.LINE_AA)

    def draw_history(self):
        width, height = PLOT_SIZE
        img = solid((height, width), (255, 255, 255)).copy()
        write(img, "Position uncertainty of the Kalman filter: 1 sigma along the major axis [mm]", (PLOT_PAD, 28))
        write(img, "camera + wheels", (width - 430, 28), FUSED)
        write(img, "wheels only (camera hidden)", (width - 265, 28), WHEELS_ONLY)
        cv2.line(img, (PLOT_PAD, height - PLOT_PAD), (width - PLOT_PAD, height - PLOT_PAD), TEXT, 1)
        if not self.history:
            return img
        start, now = self.history[0][1][0][0], self.history[-1][1][-1][0]
        span = max(now - start, MIN_PLOT_SPAN_S)
        top = 1.25 * max(sigma for _, samples in self.history for _, sigma in samples)
        curves = []
        for seen, samples in self.history:
            t, sigma = np.array(samples).T
            x = PLOT_PAD + (width - 2 * PLOT_PAD) * (t - start) / span
            y = height - PLOT_PAD - (height - 2 * PLOT_PAD) * sigma / top
            curves.append((seen, np.column_stack([x, y]).astype(np.int32)))
        for seen, curve in curves:
            if not seen:
                cv2.rectangle(img, (int(curve[0, 0]), PLOT_PAD), (int(curve[-1, 0]), height - PLOT_PAD), HIDDEN, -1)
        for seen, curve in curves:
            cv2.polylines(img, [curve], False, FUSED if seen else WHEELS_ONLY, 2, cv2.LINE_AA)
        last_x, last_y = curves[-1][1][-1]
        write(img, f"{self.history[-1][1][-1][1]:.2f}", (int(last_x) + 6, int(last_y) + 5))
        write(img, f"{top:.2f}", (4, PLOT_PAD + 5), size=0.5)
        write(img, "0", (PLOT_PAD - 16, height - PLOT_PAD + 5), size=0.5)
        write(img, "0 s", (PLOT_PAD, height - 14), size=0.5)
        write(img, f"{span:.0f} s", (width - PLOT_PAD - 30, height - 14), size=0.5)
        return img

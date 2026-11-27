import asyncio
import time
import traceback
from collections import deque
from functools import lru_cache

import cv2
import ipywidgets as w
import numpy as np
from IPython.display import display

from local_nav import PROX_RANGE_MM, prox_to_mm
from nav import create_costmap

LAYERS = {
    "Obstacles": (120, 40, 140),
    "Margin": (40, 190, 250),
    "Path": (230, 150, 20),
    "Goal": (60, 40, 230),
    "Vision": (60, 180, 40),
    "Kalman": (0, 110, 255),
    "Trail": (110, 170, 255),
    "Sensors": (220, 210, 40),
    "Info": (40, 40, 40),
}
BUTTONS = [("Go to target", "play", "success"), ("Stop", "stop", "danger"), ("Scan map", "refresh", "info"),
           ("Quit", "power-off", "")]
SENSORS = [(62, 45, 40), (73, 25, 18), (78, 0, 0), (73, -25, -18), (62, -45, -40)]
BADGES = {"IDLE": "#78909c", "GOAL REACHED": "#2e7d32", "NO PATH": "#c62828", "ROBOT NOT DETECTED": "#c62828",
          "MAP NOT DETECTED": "#c62828", "SENSE WALL": "#ef6c00", "STRAIGHT": "#ef6c00", "STOPPED": "#78909c"}


def html_color(bgr):
    return "#%02x%02x%02x" % bgr[::-1]


@lru_cache
def solid(shape, color):
    return np.full((*shape, 3), color, np.uint8)


def blend(img, mask, paint, alpha):
    cv2.copyTo(cv2.addWeighted(img, 1 - alpha, paint, alpha, 0), mask, img)


def jpeg(img):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def grid_to_mask(arena, cells):
    return cv2.resize(np.flipud(cells).astype(np.uint8), arena.shape, interpolation=cv2.INTER_NEAREST)


def fit(img, width):
    return cv2.resize(img, (width, img.shape[0] * width // img.shape[1]))


def caption(img, lines):
    height = 24 * len(lines) + 12
    img[:height, :430] = (img[:height, :430] * 0.35).astype(np.uint8)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (12, 28 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def panel(title, image):
    return w.VBox([w.HTML(f"<b>{title}</b>"), image], layout=w.Layout(width="50%"))


class Gui:

    def __init__(self):
        self.camera, self.map = (w.Image(format="jpeg", layout=w.Layout(width="100%")) for _ in range(2))
        self.status, self.log = w.HTML(), w.Output()
        self.buttons = [w.Button(description=d, icon=i, button_style=s) for d, i, s in BUTTONS]
        self.layers = {name: w.Checkbox(value=True, indent=False, layout=w.Layout(width="auto"),
                                        description=f"<b style='color:{html_color(c)}'>&#9679;</b> {name}",
                                        description_allow_html=True) for name, c in LAYERS.items()}
        for button in self.buttons:
            button.on_click(self.click)
        self.command, self.running, self.fps = None, True, 0.0
        self.trail = deque(maxlen=600)
        self.static_of = self.obstacles = self.margin = None
        display(w.VBox([w.HTML("<h3 style='margin:0'>Thymio navigation</h3>"),
                        w.HBox([*self.buttons, self.status], layout=w.Layout(align_items="center")),
                        w.HBox([panel("Camera", self.camera), panel("Detected map", self.map)]),
                        w.HBox(list(self.layers.values()), layout=w.Layout(flex_flow="row wrap")), self.log]))

    def click(self, button):
        self.command = button.description
        self.running &= button.description != "Quit"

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

    def badge(self, state, details):
        color = BADGES.get(state, "#1565c0")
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

    def show(self, arena, frame, z=None, ekf=None, controller=None, goal=None, prox=None):
        if arena.grid is None:
            self.camera.value = jpeg(caption(fit(frame, arena.shape[0]), ["Map not detected: show the whole black frame"]))
            self.map.value = jpeg(solid(arena.shape[::-1], (255, 255, 255)))
            return self.badge("MAP NOT DETECTED", "")
        if ekf is not None:
            self.trail.append(ekf.pose[:2].copy())
        state = "ROBOT NOT DETECTED" if ekf is None else controller.state if controller else "IDLE"
        views = [arena.warp(frame), solid(arena.shape[::-1], (255, 255, 255)).copy()]
        for view in views:
            self.draw(view, arena, z, ekf, controller, goal, prox)
        camera = frame.copy()
        cv2.warpPerspective(views[0], arena.homography, frame.shape[1::-1], camera, cv2.WARP_INVERSE_MAP,
                            cv2.BORDER_TRANSPARENT)
        cv2.polylines(camera, [arena.corners.astype(np.int32)], True, LAYERS["Vision"], 2, cv2.LINE_AA)
        camera = fit(camera, arena.shape[0])
        if ekf is not None and self.on("Info"):
            (x, y, theta), (sx, sy, st) = ekf.pose, np.sqrt(np.diag(ekf.covariance))
            seen = "measuring" if z is not None else "hidden: odometry only"
            caption(camera, [state, f"Kalman  x {x:6.1f} mm   y {y:6.1f} mm   theta {np.degrees(theta):6.1f} deg",
                             f"sigma   x {sx:5.2f} mm  y {sy:5.2f} mm  theta {np.degrees(st):5.2f} deg",
                             f"camera  {seen}   {self.fps:4.1f} fps"])
        self.camera.value, self.map.value = jpeg(camera), jpeg(views[1])
        self.badge(state, f"camera {'&#10003;' if z is not None else '&#10007;'} &nbsp; "
                          f"goal {'&#10003;' if goal is not None else '&#10007;'} &nbsp; {self.fps:.0f} fps")

    def draw(self, img, arena, z, ekf, controller, goal, prox):
        px = arena.to_px
        obstacles, margin = self.static_layers(arena)
        if self.on("Obstacles"):
            blend(img, obstacles, solid(img.shape[:2], LAYERS["Obstacles"]), 0.55)
        if self.on("Margin"):
            cv2.drawContours(img, margin, -1, LAYERS["Margin"], 2, cv2.LINE_AA)
        if controller is not None and controller.path and self.on("Path"):
            target = controller.follower.points[controller.follower.target]
            cv2.polylines(img, [np.array([px(p) for p in controller.path])], False, LAYERS["Path"], 2, cv2.LINE_AA)
            cv2.circle(img, px(target), 6, LAYERS["Path"], 2, cv2.LINE_AA)
        if goal is not None and self.on("Goal"):
            cv2.drawMarker(img, px(goal), LAYERS["Goal"], cv2.MARKER_STAR, 30, 3, cv2.LINE_AA)
        if len(self.trail) > 1 and self.on("Trail"):
            cv2.polylines(img, [np.array([px(p) for p in self.trail])], False, LAYERS["Trail"], 2, cv2.LINE_AA)
        if ekf is not None and prox is not None and self.on("Sensors"):
            self.draw_sensors(img, arena, ekf.pose, prox_to_mm(prox[:5]))
        if z is not None and self.on("Vision"):
            self.draw_pose(img, arena, z, LAYERS["Vision"], 4)
        if ekf is not None and self.on("Kalman"):
            self.draw_uncertainty(img, arena, ekf.pose, ekf.covariance, LAYERS["Kalman"])
            self.draw_pose(img, arena, ekf.pose, LAYERS["Kalman"], 6)

    def draw_pose(self, img, arena, pose, color, radius):
        tip = pose[:2] + 50 * np.array([np.cos(pose[2]), np.sin(pose[2])])
        cv2.arrowedLine(img, arena.to_px(pose), arena.to_px(tip), color, 2, cv2.LINE_AA, tipLength=0.3)
        cv2.circle(img, arena.to_px(pose), radius, color, -1, cv2.LINE_AA)
        cv2.circle(img, arena.to_px(pose), radius, (255, 255, 255), 1, cv2.LINE_AA)

    def draw_uncertainty(self, img, arena, pose, covariance, color):
        values, vectors = np.linalg.eigh(covariance[:2, :2])
        minor, major = np.maximum(np.sqrt(5.991 * np.maximum(values, 0)) * arena.scale, 1).astype(int)
        center, angle = arena.to_px(pose), -np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
        heading, spread = -np.degrees(pose[2]), 2 * np.degrees(np.sqrt(covariance[2, 2]))
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.ellipse(mask, center, (major, minor), angle, 0, 360, 255, -1)
        cv2.ellipse(mask, center, (int(90 * arena.scale),) * 2, heading, -spread, spread, 255, -1)
        blend(img, mask, solid(img.shape[:2], color), 0.3)
        cv2.ellipse(img, center, (major, minor), angle, 0, 360, color, 1, cv2.LINE_AA)

    def draw_sensors(self, img, arena, pose, dists):
        x, y, theta = pose
        c, s = np.cos(theta), np.sin(theta)
        for (sx, sy, angle), dist in zip(SENSORS, dists):
            if dist < PROX_RANGE_MM:
                origin = np.array([x + sx * c - sy * s, y + sx * s + sy * c])
                ray = theta + np.radians(angle)
                hit = origin + dist * np.array([np.cos(ray), np.sin(ray)])
                cv2.line(img, arena.to_px(origin), arena.to_px(hit), LAYERS["Sensors"], 2, cv2.LINE_AA)
                cv2.circle(img, arena.to_px(hit), 4, LAYERS["Sensors"], -1, cv2.LINE_AA)

import threading
import cv2
import numpy as np

VIEW_WIDTH = 800
CELL_MM = 10
ROBOT_MASK_MM = 100
MARKERS_AHEAD_OF_AXLE_MM = 20
MARKER_SPACING_MM = (30, 100)
MIN_OBSTACLE_MM2 = 400
DARKNESS = 0.5
KERNEL = np.ones((5, 5), np.uint8)


class WifiCamera:

    def __init__(self, url):
        self.capture = cv2.VideoCapture(url)
        self.ok, self.frame = self.capture.read()
        if not self.ok:
            raise RuntimeError(f"No image from {url}: check the app, the WiFi and the IP address")
        self.running = True
        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        while self.running and self.ok:
            self.ok, self.frame = self.capture.read()
        self.capture.release()

    def read(self):
        return self.ok, self.frame

    def release(self):
        self.running = False


def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    d = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(d)]
    rect[3] = pts[np.argmax(d)]
    return rect


def find_map(img):
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    contours, _ = cv2.findContours(cv2.Canny(gray, 50, 150), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    approx = cv2.approxPolyDP(largest, 0.02 * cv2.arcLength(largest, True), True)
    return order_points(approx.reshape(4, 2).astype("float32")) if len(approx) == 4 else None


def detect_walls(img, min_area):
    value = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2], (5, 5), 0)
    _, thresh = cv2.threshold(value, DARKNESS * np.median(value), 255, cv2.THRESH_BINARY_INV)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(thresh, cv2.MORPH_OPEN, KERNEL), 4)
    big = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] > min_area) + 1
    return np.isin(labels, big).astype(np.uint8) * 255


def find_light(mask, min_area=20):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    M = cv2.moments(largest)
    if cv2.contourArea(largest) < min_area or M["m00"] == 0:
        return None
    return np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])


def color_mask(hsv, *ranges):
    mask = sum(cv2.inRange(hsv, np.array(low), np.array(high)) for low, high in ranges)
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, KERNEL)


def detect_thymio(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = find_light(color_mask(hsv, ([35, 80, 80], [85, 255, 255])))
    blue = find_light(color_mask(hsv, ([90, 80, 80], [120, 255, 255])))
    return None if green is None or blue is None else (green, blue)


def detect_goal(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return find_light(color_mask(hsv, ([0, 120, 70], [10, 255, 255]), ([170, 120, 70], [179, 255, 255])))


class Arena:

    def __init__(self, size_mm):
        self.size = np.array(size_mm, float)
        self.scale = VIEW_WIDTH / self.size[0]
        self.shape = tuple(np.round(self.size * self.scale).astype(int))
        self.homography = self.grid = self.corners = None

    def to_mm(self, px):
        return np.array([px[0], self.shape[1] - px[1]]) / self.scale

    def to_px(self, mm):
        return int(mm[0] * self.scale), int(self.shape[1] - mm[1] * self.scale)

    def warp(self, frame):
        return cv2.warpPerspective(frame, self.homography, self.shape)

    def hide_robot(self, img, robot, color):
        if robot is not None:
            cv2.circle(img, self.to_px(robot), int(ROBOT_MASK_MM * self.scale), color, -1)
        return img

    def scan(self, frame):
        corners = find_map(frame)
        if corners is None:
            return False
        w, h = self.shape
        self.corners = corners
        self.homography = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        top = self.warp(frame)
        walls = self.hide_robot(detect_walls(top, MIN_OBSTACLE_MM2 * self.scale ** 2), self.robot(top), 0)
        rows, cols = (self.size[::-1] / CELL_MM).astype(int)
        self.grid = np.flipud(cv2.resize(walls, (cols, rows), interpolation=cv2.INTER_AREA) > 0)
        return True

    def robot(self, top):
        markers = detect_thymio(top)
        if markers is None:
            return None
        front, back = map(self.to_mm, markers)
        dx, dy = front - back
        spacing = np.hypot(dx, dy)
        if not MARKER_SPACING_MM[0] < spacing < MARKER_SPACING_MM[1]:
            return None
        x, y = (front + back) / 2 - MARKERS_AHEAD_OF_AXLE_MM * np.array([dx, dy]) / spacing
        return np.array([x, y, np.arctan2(dy, dx)])

    def goal(self, top, robot=None):
        found = detect_goal(self.hide_robot(top.copy(), robot, (255, 255, 255)))
        return None if found is None else self.to_mm(found)

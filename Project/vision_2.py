import threading
import cv2
import numpy as np

VIEW_WIDTH = 800
CELL_MM = 10
CORNER_IDS = (0, 1, 2, 3)
ROBOT_ID = 4
CORNER_MASK_MM = 60
ROBOT_MASK_MM = 100
MARKER_AHEAD_OF_AXLE_MM = 0
MIN_OBSTACLE_MM2 = 400
WALL_MAX_GRAY = 60
KERNEL = np.ones((5, 5), np.uint8)
DETECTOR = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))


class Camera:

    def __init__(self, source):
        if isinstance(source, int):
            self.capture = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        else:
            self.capture = cv2.VideoCapture(source)
        self.ok, self.frame = self.capture.read()
        if not self.ok:
            raise RuntimeError(f"No image from camera {source}")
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


def detect_markers(img):
    corners, ids, _ = DETECTOR.detectMarkers(img)
    return {} if ids is None else {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners)}


def detect_walls(img, min_area):
    _, dark = cv2.threshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), WALL_MAX_GRAY, 255, cv2.THRESH_BINARY_INV)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark, 4)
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


def detect_goal(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255)) | cv2.inRange(hsv, (170, 120, 70), (179, 255, 255))
    return find_light(cv2.morphologyEx(red, cv2.MORPH_OPEN, KERNEL))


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

    def hide_markers(self, img, robot):
        width, height = self.size
        for corner in [(0, 0), (width, 0), (width, height), (0, height)]:
            cv2.circle(img, self.to_px(corner), int(CORNER_MASK_MM * self.scale), (255, 255, 255), -1)
        if robot is not None:
            cv2.circle(img, self.to_px(robot), int(ROBOT_MASK_MM * self.scale), (255, 255, 255), -1)
        return img

    def scan(self, frame):
        markers = detect_markers(frame)
        if not all(i in markers for i in CORNER_IDS):
            return False
        w, h = self.shape
        self.corners = np.float32([markers[i].mean(axis=0) for i in CORNER_IDS])
        self.homography = cv2.getPerspectiveTransform(self.corners, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        top = self.warp(frame)
        walls = detect_walls(self.hide_markers(top, self.robot(top)), MIN_OBSTACLE_MM2 * self.scale ** 2)
        rows, cols = (self.size[::-1] / CELL_MM).astype(int)
        self.grid = np.flipud(cv2.resize(walls, (cols, rows), interpolation=cv2.INTER_AREA) > 0)
        return True

    def robot(self, top):
        marker = detect_markers(top).get(ROBOT_ID)
        if marker is None:
            return None
        front, back = self.to_mm(marker[:2].mean(axis=0)), self.to_mm(marker[2:].mean(axis=0))
        heading = np.arctan2(front[1] - back[1], front[0] - back[0])
        x, y = (front + back) / 2 - MARKER_AHEAD_OF_AXLE_MM * np.array([np.cos(heading), np.sin(heading)])
        return np.array([x, y, heading])

    def goal(self, top, robot=None):
        found = detect_goal(self.hide_markers(top.copy(), robot))
        return None if found is None else self.to_mm(found)

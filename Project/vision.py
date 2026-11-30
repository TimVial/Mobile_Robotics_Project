import threading
import cv2
import numpy as np

THRESHOLD = 60
MIN_AREA = 850
MIN_AREA_CIRCLE = 20
MIN_CELL_VALUE = 100
CORNER_IDS = (0, 1, 2, 3)
ROBOT_ID = 4

VIEW_WIDTH = 800
CELL_MM = 10
CORNER_MASK_MM = 60
ROBOT_MASK_MM = 100
MARKER_AHEAD_OF_AXLE_MM = 0

detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
                                   cv2.aruco.DetectorParameters())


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
        return self.ok, cv2.rotate(self.frame, cv2.ROTATE_90_CLOCKWISE) if self.ok else None

    def release(self):
        self.running = False


def aruco_corners(img, ids=CORNER_IDS):
    corners, found_ids, _ = detector.detectMarkers(img)
    markers = {} if found_ids is None else {int(i): c.reshape(4, 2) for i, c in zip(found_ids.flatten(), corners)}
    if not all(i in markers for i in ids):
        return None, markers
    return np.float32([markers[i].mean(axis=0) for i in ids]), markers


def detect_obstacles(img):
    _, thresh = cv2.threshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, 4, cv2.CV_32S)
    large = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] > MIN_AREA]
    return np.isin(labels, large).astype(np.uint8) * 255


def to_grid_walls(walls, rows, cols):
    return cv2.resize(walls, (cols, rows), interpolation=cv2.INTER_AREA) > MIN_CELL_VALUE


def find_light(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    M = cv2.moments(largest)
    if cv2.contourArea(largest) < MIN_AREA_CIRCLE or M["m00"] == 0:
        return None
    return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])


def detect_finish(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, np.array([0, 120, 70]), np.array([10, 255, 255]))
    red |= cv2.inRange(hsv, np.array([170, 120, 70]), np.array([179, 255, 255]))
    return find_light(cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))


def detect_thymio(warped):
    corners, ids, _ = detector.detectMarkers(warped)
    if ids is None:
        return None
    for marker_id, c in zip(ids.flatten(), corners):
        if int(marker_id) == ROBOT_ID:
            c = c.reshape(4, 2)
            front, back = (c[0] + c[1]) / 2, (c[2] + c[3]) / 2
            return c.mean(axis=0), np.arctan2(front[1] - back[1], front[0] - back[0])
    return None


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
        corners, _ = aruco_corners(frame)
        if corners is None:
            return False
        w, h = self.shape
        self.corners = corners
        self.homography = cv2.getPerspectiveTransform(corners, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        top = self.warp(frame)
        walls = detect_obstacles(self.hide_markers(top, self.robot(top)))
        rows, cols = (self.size[::-1] / CELL_MM).astype(int)
        self.grid = np.flipud(to_grid_walls(walls, rows, cols))
        return True

    def robot(self, top):
        found = detect_thymio(top)
        if found is None:
            return None
        center, theta = found
        heading = -theta
        x, y = self.to_mm(center) - MARKER_AHEAD_OF_AXLE_MM * np.array([np.cos(heading), np.sin(heading)])
        return np.array([x, y, heading])

    def goal(self, top, robot=None):
        found = detect_finish(self.hide_markers(top.copy(), robot))
        return None if found is None else self.to_mm(found)

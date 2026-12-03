import math
import numpy as np

WHEEL_BASE = 95.0
SPEED_FACTOR = 0.3375
TRAVEL_FACTOR = 0.3482
MAX_TARGET = 500
ANGLE_UNITS = 32768 / math.pi
LOOKAHEAD_MM = 80.0
GOAL_TOLERANCE_MM = 20.0
MAX_HEADING_ERROR = 10 * 32768 // 180


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def clip(value, lower, upper):
    return max(lower, min(value, upper))


def twist_to_wheels(v, omega):
    return v - 0.5 * WHEEL_BASE * omega, v + 0.5 * WHEEL_BASE * omega


def wheels_to_targets(v_left, v_right):
    left, right = v_left / SPEED_FACTOR, v_right / SPEED_FACTOR
    scale = max(1.0, abs(left) / MAX_TARGET, abs(right) / MAX_TARGET)
    return int(round(left / scale)), int(round(right / scale))


def targets_to_wheels(left, right):
    return left * SPEED_FACTOR, right * SPEED_FACTOR


def distance_traveled(wheel_speeds, dt):
    return 0.5 * sum(wheel_speeds) * TRAVEL_FACTOR * dt


def command(base=0, corr=0):
    return base * SPEED_FACTOR, 2.0 * corr * SPEED_FACTOR / WHEEL_BASE


def angle_error(target, heading):
    error = int(round(wrap_angle(target - heading) * ANGLE_UNITS))
    return 32767 if error == -32768 else error


def rotation(target, heading):
    error = angle_error(target, heading)
    if abs(error) <= 546:
        return 0, error
    corr = math.trunc(error / 50)
    return (clip(corr, 40, 100) if error > 0 else clip(corr, -100, -40)), error


def rotate_to(target, heading):
    corr, _ = rotation(target, heading)
    v, omega = command(0, corr)
    return v, omega, corr == 0


def follow_heading(target, heading, base=60, max_corr=15):
    corr = clip(math.trunc(angle_error(target, heading) / 80), -max_corr, max_corr)
    return command(base, corr)


def wall_correction(away, push):
    push = clip(push, 0, 35)
    return command(60 - (60 * push) // 35, away * push)


class MotionController:

    def __init__(self, path):
        points = np.asarray(path, dtype=float)
        self.path = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9]]
        self.vectors = np.diff(self.path, axis=0)
        self.lengths = np.linalg.norm(self.vectors, axis=1)
        self.arc = np.r_[0.0, np.cumsum(self.lengths)]
        self.steering = False

    def locate(self, position):
        t = np.clip(np.sum((position - self.path[:-1]) * self.vectors, axis=1) / self.lengths ** 2, 0.0, 1.0)
        distances = np.linalg.norm(self.path[:-1] + t[:, None] * self.vectors - position, axis=1)
        i = int(np.argmin(distances))
        return float(distances[i]), float(self.arc[i] + t[i] * self.lengths[i])

    def reached(self, position):
        return np.linalg.norm(self.path[-1] - position) < GOAL_TOLERANCE_MM

    def point_at(self, progress):
        progress = clip(progress, 0.0, self.arc[-1])
        i = min(int(np.searchsorted(self.arc, progress, side="right")) - 1, len(self.vectors) - 1)
        return self.path[i] + (progress - self.arc[i]) / self.lengths[i] * self.vectors[i]

    def bearing(self, pose, progress):
        target = self.point_at(progress + LOOKAHEAD_MM)
        return math.atan2(target[1] - pose[1], target[0] - pose[0])

    def follow(self, pose, progress, slow=False):
        corr, error = rotation(self.bearing(pose, progress), pose[2])
        if abs(error) > MAX_HEADING_ERROR:
            self.steering = True
        elif corr == 0:
            self.steering = False
        if not self.steering:
            corr = 0
        base = 120 - abs(error) // 70 if abs(error) < 5461 else 0
        return command(min(base, 60) if slow else base, corr)

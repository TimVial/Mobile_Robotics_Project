import math
import numpy as np


WHEEL_BASE = 95.0
SPEED_FACTOR = 0.3375
TRAVEL_FACTOR = 0.3482
MAX_TARGET = 500


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def clip(value, lower, upper):
    return max(lower, min(value, upper))


def twist_to_wheels(v, omega, wheel_base=WHEEL_BASE):
    return v - 0.5 * wheel_base * omega, v + 0.5 * wheel_base * omega


def wheels_to_twist(v_left, v_right, wheel_base=WHEEL_BASE):
    return 0.5 * (v_left + v_right), (v_right - v_left) / wheel_base


def wheels_to_targets(v_left, v_right, speed_factor=SPEED_FACTOR):
    left, right = v_left / speed_factor, v_right / speed_factor
    scale = max(1.0, abs(left) / MAX_TARGET, abs(right) / MAX_TARGET)
    return int(round(left / scale)), int(round(right / scale))


def targets_to_wheels(left, right, speed_factor=SPEED_FACTOR):
    return left * speed_factor, right * speed_factor


class MotionController:

    def __init__(self, path, speed_factor=SPEED_FACTOR, wheel_base=WHEEL_BASE,
                 travel_factor=TRAVEL_FACTOR):

        self.speed_factor = float(speed_factor)
        self.wheel_base = float(wheel_base)
        self.travel_factor = float(travel_factor)

        calibration = (self.speed_factor, self.wheel_base, self.travel_factor)

        if not all(math.isfinite(value) and value > 0 for value in calibration):
            raise ValueError("Invalid motor calibration")

        self.lookahead = 80.0
        self.goal_tolerance = 20.0
        self.max_heading_error = 10 * 32768 // 180
        self.angle_units = 32768.0 / math.pi

        self.set_path(path)

    def set_path(self, path):

        points = np.asarray(path, dtype=float)

        if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0:
            raise ValueError("path must contain (x, y) points in mm")

        if not np.all(np.isfinite(points)):
            raise ValueError("Invalid path coordinates")

        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-9]

        self.path = points[keep].copy()
        self.vectors = np.diff(self.path, axis=0)
        self.lengths = np.linalg.norm(self.vectors, axis=1)
        self.arc = np.r_[0.0, np.cumsum(self.lengths)]

        self.reset()

    def reset(self):
        self.steering = False

    def _project(self, position):

        if len(self.path) == 1:
            delta = self.path[0] - position
            return float(np.linalg.norm(delta)), 0.0, math.atan2(delta[1], delta[0])

        t = np.sum((position - self.path[:-1]) * self.vectors, axis=1)
        t = np.clip(t / self.lengths**2, 0.0, 1.0)

        projections = self.path[:-1] + t[:, None] * self.vectors
        distances = np.linalg.norm(projections - position, axis=1)

        i = int(np.argmin(distances))
        progress = self.arc[i] + t[i] * self.lengths[i]

        j = min(int(np.searchsorted(self.arc, progress, side="right") - 1),
                len(self.vectors) - 1)

        heading = math.atan2(self.vectors[j, 1], self.vectors[j, 0])

        return float(distances[i]), float(progress), heading

    def _path_point(self, progress):

        if len(self.path) == 1:
            return self.path[0]

        progress = clip(progress, 0.0, self.arc[-1])

        i = min(int(np.searchsorted(self.arc, progress, side="right") - 1),
                len(self.vectors) - 1)

        t = (progress - self.arc[i]) / self.lengths[i]

        return self.path[i] + t * self.vectors[i]

    def path_info(self, pose):

        position = np.asarray(pose, dtype=float)[:2]
        distance, progress, heading = self._project(position)

        reached = bool(
            np.linalg.norm(self.path[-1] - position) < self.goal_tolerance
        )

        return distance, progress, heading, reached

    def angle_error(self, target, heading):

        error = int(round(wrap_angle(target - heading) * self.angle_units))

        return 32767 if error == -32768 else error

    def corner_heading(self, heading, away):
        return wrap_angle(heading - away * math.pi / 2)

    def _rotate(self, target, heading):

        error = self.angle_error(target, heading)
        corr = 0

        if abs(error) > 546:
            corr = math.trunc(error / 50)
            corr = clip(corr, 40, 100) if error > 0 else clip(corr, -100, -40)

        return corr, error

    def command(self, base=0, corr=0):
        """base/corr are motor units; output is (mm/s, rad/s)."""

        return (
            float(base * self.speed_factor),
            float(2.0 * corr * self.speed_factor / self.wheel_base),
        )

    def rotate_to(self, target, heading):

        corr, _ = self._rotate(target, heading)
        v, omega = self.command(0, corr)

        return v, omega, corr == 0

    def follow_heading(self, target, heading, base=60, max_corr=15):

        error = self.angle_error(target, heading)
        corr = clip(math.trunc(error / 80), -max_corr, max_corr)

        return self.command(base, corr)

    def follow_path(self, pose, progress=None, slow=False):

        position = np.asarray(pose, dtype=float)[:2]

        if progress is None:
            _, progress, _ = self._project(position)

        target = self._path_point(progress + self.lookahead)

        target_heading = math.atan2(
            target[1] - position[1],
            target[0] - position[0],
        )

        corr, error = self._rotate(target_heading, float(pose[2]))

        if abs(error) > self.max_heading_error:
            self.steering = True
        elif corr == 0:
            self.steering = False

        if not self.steering:
            corr = 0

        base = 120 - abs(error) // 70 if abs(error) < 5461 else 0

        if slow:
            base = min(base, 60)

        return self.command(base, corr)

    def wall_correction(self, away, push):

        push = clip(push, 0, 35)

        return self.command(60 - (60 * push) // 35, away * push)

    def distance_traveled(self, wheel_speeds, dt):

        wheels = np.asarray(wheel_speeds, dtype=float)

        return 0.5 * float(wheels.sum()) * self.travel_factor * dt

    def to_targets(self, v, omega):

        left, right = twist_to_wheels(v, omega, self.wheel_base)

        return wheels_to_targets(left, right, self.speed_factor)

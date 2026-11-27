import math
import numpy as np
from kalman import WHEEL_DISTANCE
from local_nav import LocalNavigation
from nav import global_navigation

SPEED_FACTOR = 0.3482
MAX_TARGET = 500
REPLAN_DIST = 100.0


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def twist_to_wheels(v, omega):
    return v - 0.5 * WHEEL_DISTANCE * omega, v + 0.5 * WHEEL_DISTANCE * omega


def wheels_to_targets(v_left, v_right):
    left, right = v_left / SPEED_FACTOR, v_right / SPEED_FACTOR
    scale = max(1.0, abs(left) / MAX_TARGET, abs(right) / MAX_TARGET)
    return int(round(left / scale)), int(round(right / scale))


def targets_to_wheels(left, right):
    return left * SPEED_FACTOR, right * SPEED_FACTOR


def densify(path, step):
    points = [tuple(path[0])]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, math.ceil(math.dist(a, b) / step))
        points += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(1, n + 1)]
    return points


class PathFollower:

    def __init__(self, path, v_max=80.0, k_alpha=2.0, omega_max=1.5, lookahead=80.0, k_rho=1.0,
                 goal_damping=50.0, goal_tol=15.0, resolution=10.0, window=30):
        self.v_max = v_max
        self.k_alpha = k_alpha
        self.omega_max = omega_max
        self.lookahead = lookahead
        self.k_rho = k_rho
        self.goal_damping = goal_damping
        self.goal_tol = goal_tol
        self.resolution = resolution
        self.window = window
        self.set_path(path)

    def set_path(self, path):
        self.points = densify(path, self.resolution) if path else []
        self.arc = np.r_[0.0, np.cumsum(np.hypot(*np.diff(self.points, axis=0).T))] if self.points else []
        self.closest = self.target = 0
        self.distance = self.progress = 0.0
        self.finished = not self.points

    def track(self, x, y):
        window = range(max(0, self.closest - self.window), min(len(self.points), self.closest + self.window))
        self.closest = min(window, key=lambda i: math.dist(self.points[i], (x, y)))
        self.distance = math.dist(self.points[self.closest], (x, y))
        self.progress = self.arc[self.closest]

    def step(self, pose):
        if self.finished:
            return 0.0, 0.0
        x, y, theta = pose
        goal = self.points[-1]
        rho_goal = math.hypot(goal[0] - x, goal[1] - y)
        if rho_goal < self.goal_tol:
            self.finished = True
            return 0.0, 0.0
        self.track(x, y)
        self.target = next((i for i in range(self.closest, len(self.points))
                            if math.dist(self.points[i], (x, y)) > self.lookahead), len(self.points) - 1)
        tx, ty = self.points[self.target]
        alpha = wrap_angle(math.atan2(ty - y, tx - x) - theta)
        omega = max(-self.omega_max, min(self.omega_max, self.k_alpha * alpha))
        v = self.v_max * max(math.cos(alpha), 0.0)
        if self.target == len(self.points) - 1:
            v = min(v, self.k_rho * rho_goal)
            omega *= min(1.0, rho_goal / self.goal_damping)
        return v, omega


class MotionController:

    def __init__(self, obstacle_map, pose, goal):
        self.obstacle_map, self.goal = obstacle_map, goal
        self.plan(pose)

    def plan(self, pose):
        self.path = global_navigation(self.obstacle_map, pose[:2], self.goal)
        self.follower = PathFollower(self.path)
        self.local = LocalNavigation()
        self.state = "PATH PLANNED" if self.path else "NO PATH"

    def step(self, pose, prox):
        if self.follower.finished:
            self.state = "GOAL REACHED" if self.path else "NO PATH"
            return 0, 0
        f = self.follower
        path_command = f.step(pose)
        command = self.local.step(path_command, pose, prox, f.distance, f.progress)
        self.state = self.local.state
        if self.state == "FOLLOW PATH" and f.distance > REPLAN_DIST:
            self.plan(pose)
        return wheels_to_targets(*twist_to_wheels(*command))

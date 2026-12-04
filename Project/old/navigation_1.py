import numpy as np
from local_nav import LocalNavigation
from motion_control import PathFollower, twist_to_wheels, wheels_to_targets
from global_nav import global_navigation

REPLAN_MM = 100


class Navigator:

    def __init__(self, grid, pose, goal):
        self.grid, self.goal = grid, goal
        self.plan(pose)

    def plan(self, pose):
        self.path = global_navigation(self.grid, pose[:2], self.goal)
        self.state = "PATH PLANNED" if self.path else "NO PATH"
        if self.path:
            self.follower = PathFollower(self.path)
            self.progress = np.r_[0.0, np.cumsum(np.hypot(*np.diff(self.follower.points, axis=0).T))]
            self.local = LocalNavigation()

    def step(self, pose, prox, speeds, dt):
        if not self.path or self.follower.finished:
            return 0, 0
        path_command = self.follower.step(pose)
        if self.follower.finished:
            self.state = "GOAL REACHED"
            return 0, 0
        closest = self.follower.closest
        distance = np.hypot(*(np.array(self.follower.points[closest]) - pose[:2]))
        command = self.local.step(path_command, pose, prox, distance, self.progress[closest])
        self.state = self.local.state
        if self.state == "FOLLOW PATH" and distance > REPLAN_MM:
            self.plan(pose)
        return wheels_to_targets(*twist_to_wheels(*command))

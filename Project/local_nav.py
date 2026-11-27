import numpy as np

PROX_AT_CONTACT = 5739.9
PROX_PER_MM = 33.947
PROX_RANGE_MM = 150

FRONT_MM = 60
CLEAR_MM = 100
WALL_MM = 80
WALL_GAIN = 0.01
LEFT_TURN = np.radians(30)
AROUND_TURN = np.radians(25)
PASS_STOPS = 3
MAX_BLIND_STOPS = 12
STEP_MM = 40
SPEED = 50.0
TURN_SPEED = 1.0
ALIGNED = np.radians(3)
REJOIN_MM = 30
REJOIN_PROGRESS_MM = 150


def prox_to_mm(prox):
    return np.clip((PROX_AT_CONTACT - np.asarray(prox, float)) / PROX_PER_MM, 0, PROX_RANGE_MM)


def obstacle_distances(prox):
    dists = prox_to_mm(prox[:5])
    return dists[1:4].min(), dists[4]


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


class LocalNavigation:

    def __init__(self):
        self.state = "FOLLOW PATH"

    def step(self, path_command, pose, prox, path_distance, path_progress):
        front, right = obstacle_distances(prox)
        if self.state == "FOLLOW PATH":
            return self.follow_path(path_command, pose, front, right, path_progress)
        if self.back_on_path(front, path_distance, path_progress):
            self.state = "FOLLOW PATH"
            return path_command
        if self.state == "STRAIGHT":
            return self.straight(pose, front, right)
        return self.sense_wall(pose)

    def back_on_path(self, front, path_distance, path_progress):
        passed = path_progress > self.entry + REJOIN_PROGRESS_MM
        return passed and path_distance < REJOIN_MM and front > CLEAR_MM

    def follow_path(self, path_command, pose, front, right, path_progress):
        if front > FRONT_MM:
            return path_command
        self.entry, self.blind_stops = path_progress, 0
        return self.stop(pose, front, right)

    def straight(self, pose, front, right):
        if front > FRONT_MM and np.hypot(*(pose[:2] - self.start)) < STEP_MM:
            return SPEED, 0.0
        return self.stop(pose, front, right)

    def stop(self, pose, front, right):
        self.blind_stops = self.blind_stops + 1 if min(front, right) >= PROX_RANGE_MM else 0
        self.state = "SENSE WALL" if self.blind_stops <= MAX_BLIND_STOPS else "FOLLOW PATH"
        self.heading = pose[2] + self.turn(front, right)
        return 0.0, 0.0

    def turn(self, front, right):
        if front < FRONT_MM:
            return LEFT_TURN
        if right < PROX_RANGE_MM:
            return WALL_GAIN * (WALL_MM - right)
        if self.blind_stops <= PASS_STOPS:
            return 0.0
        return -AROUND_TURN

    def sense_wall(self, pose):
        error = wrap(self.heading - pose[2])
        if abs(error) < ALIGNED:
            self.state, self.start = "STRAIGHT", pose[:2].copy()
        return 0.0, np.clip(2 * error, -TURN_SPEED, TURN_SPEED)

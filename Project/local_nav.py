import math
import numpy as np

from motion_control import (MotionController, angle_error, clip, command, distance_traveled, follow_heading,
                            rotate_to, wall_correction, wrap_angle)

APPROACH = 3200
FRONT_BLOCK = 2800
CLEAR = 1600
SEEN = 600
LOST = 150
RAW_BAND = 350
PASS_MM = 140.0
REJOIN_MM = 25.0
FACING_PATH = 30 * 32768 // 180
AVOIDANCE_MODES = ("CLEAR_FRONT", "FOLLOW_WALL", "PASS_EDGE", "TURN_CORNER", "SEEK_PATH")


class Local:

    def __init__(self, path):
        self.motion = MotionController(path)
        self.mode = "FOLLOW_PATH"
        self.after_corner = False

        self.away = 1
        self.wall_sensor = 4

        self.wall_seen = False
        self.wall_known = False
        self.adjusting = False
        self.left_path = False

        self.hit_progress = 0.0
        self.path_progress = 0.0
        self.dist_from_path = 0.0

        self.target_heading = 0.0
        self.tangent = 0.0
        self.pass_heading = 0.0

        self.travel = 0.0
        self.pass_distance = 0.0

        self.filtered = 0
        self.reference = 0
        self.sample_raw = 0
        self.sample_heading = 0.0
        self.sample_travel = 0.0

        self.count = 0
        self.lost = 0

    def _start_avoid(self, prox):
        if self.mode in ("FOLLOW_PATH", "SEEK_PATH"):
            strongest = 2
            for i in range(5):
                if prox[i] > prox[strongest]:
                    strongest = i
            self.away = -1 if strongest < 2 else 1
            self.wall_sensor = 0 if self.away == -1 else 4
            self.hit_progress = self.path_progress
            self.left_path = False

        self.wall_seen = False
        self.wall_known = False
        self.after_corner = False
        self.count = 0
        self.mode = "CLEAR_FRONT"

    def _follow(self, side, heading):
        self.mode = "FOLLOW_WALL"
        self.lost = 0
        self.travel = 0.0
        self.wall_known = False
        self.adjusting = False
        self.filtered = self.reference = self.sample_raw = side
        self.sample_heading = self.tangent = heading
        self.sample_travel = 0.0

    def _pass_edge(self, heading, distance=PASS_MM):
        self.mode = "PASS_EDGE"
        self.pass_heading = heading
        self.pass_distance = distance
        self.travel = 0.0

    def _path_clear(self, pose, prox):
        facing = abs(angle_error(self.motion.bearing(pose, self.path_progress), pose[2])) < FACING_PATH
        return facing and self.path_progress >= self.hit_progress and max(prox[:5]) < SEEN

    def step(self, pose, prox, dt, wheel_speeds):
        if self.mode == "DONE":
            return 0.0, 0.0, self.mode

        pose = np.asarray(pose, dtype=float)
        position, heading = pose[:2], float(pose[2])
        self.travel += distance_traveled(wheel_speeds, dt)
        self.dist_from_path, self.path_progress = self.motion.locate(position)
        front = max(prox[1:4])
        side = prox[self.wall_sensor]
        v, omega = 0.0, 0.0

        if self.mode in ("FOLLOW_WALL", "PASS_EDGE"):
            if self.dist_from_path > REJOIN_MM:
                self.left_path = True
            elif (self.left_path and self.path_progress >= self.hit_progress and front < CLEAR
                  and max(prox[:5]) < APPROACH):
                self.left_path = False
                self.mode = "SEEK_PATH"

        edge_passed = self.mode == "PASS_EDGE" and self.travel >= self.pass_distance
        if (edge_passed or self.mode == "TURN_CORNER") and self._path_clear(pose, prox):
            self.mode = "SEEK_PATH"

        if self.mode in ("FOLLOW_PATH", "SEEK_PATH"):
            if self.motion.reached(position):
                self.mode = "DONE"
            elif max(prox[:5]) >= APPROACH:
                self._start_avoid(prox)
            else:
                v, omega = self.motion.follow(pose, self.path_progress, slow=self.mode == "SEEK_PATH")
                if (self.mode == "SEEK_PATH" and self.dist_from_path <= REJOIN_MM
                        and self.path_progress >= self.hit_progress and front < CLEAR):
                    self.mode = "FOLLOW_PATH"

        elif self.mode == "CLEAR_FRONT":
            if side >= SEEN:
                self.wall_seen = True
            if front >= CLEAR:
                self.count = 0
                v, omega = command(0, self.away * 60)
            else:
                self.count += 1
                if self.count >= 3:
                    self._follow(side, heading)
                    if self.wall_seen and side <= LOST:
                        self._pass_edge(heading)

        elif self.mode == "TURN_CORNER":
            v, omega, aligned = rotate_to(self.target_heading, heading)
            self.count = self.count + 1 if aligned else 0
            if self.count >= 3:
                self.wall_seen = False
                self._follow(side, heading)

        elif self.mode == "FOLLOW_WALL":
            if front >= FRONT_BLOCK:
                self._start_avoid(prox)
                return v, omega, self.mode

            if not self.wall_seen and side >= SEEN:
                self.filtered = self.sample_raw = side
                self.sample_heading = heading
                self.sample_travel = self.travel
                self.wall_seen = True

            if not self.wall_seen:
                v, omega = follow_heading(self.tangent, heading)
                if self.travel >= 60.0:
                    v, omega = 0.0, 0.0
                    if self.after_corner:
                        self.mode = "SEEK_PATH"
                    else:
                        self._pass_edge(heading, max(PASS_MM - self.travel, 0.0))

            elif side <= LOST:
                self.lost += 1
                if self.lost >= 3:
                    self._pass_edge(heading)

            else:
                self.lost = 0
                old = self.filtered
                self.filtered = (3 * self.filtered + side) // 4
                change = self.filtered - old

                if not self.wall_known:
                    self.tangent = heading
                    push = clip(max(math.trunc((self.filtered - APPROACH) / 25), math.trunc((change - 30) / 4)), 0, 35)
                    v, omega = wall_correction(self.away, push)
                    error = angle_error(heading, self.sample_heading)
                    if push == 0 and side >= SEEN and abs(self.filtered - self.sample_raw) <= 200 and abs(error) <= 910:
                        if self.travel - self.sample_travel >= 25.0:
                            self.wall_known = True
                            self.reference = self.filtered
                    else:
                        self.sample_raw = self.filtered
                        self.sample_heading = heading
                        self.sample_travel = self.travel

                elif self.filtered > self.reference + RAW_BAND:
                    v, omega = wall_correction(self.away, (self.filtered - self.reference - RAW_BAND) // 20)
                    self.adjusting = True

                else:
                    if self.adjusting:
                        self.tangent = heading
                        self.adjusting = False
                    v, omega = follow_heading(self.tangent, heading)

        elif self.mode == "PASS_EDGE":
            if front >= FRONT_BLOCK:
                self._start_avoid(prox)
            elif side >= SEEN:
                self.wall_seen = True
                self._follow(side, heading)
            elif self.travel >= self.pass_distance:
                if self.wall_known:
                    self.target_heading = wrap_angle(self.pass_heading - self.away * math.pi / 2)
                    self.after_corner = True
                    self.count = 0
                    self.mode = "TURN_CORNER"
                else:
                    self.mode = "SEEK_PATH"
            else:
                v, omega = follow_heading(self.pass_heading, heading, base=80, max_corr=25)

        return v, omega, self.mode

import math
import numpy as np


class Local:

    def __init__(self, motion):

        self.motion = motion

        self.APPROACH = 3200
        self.FRONT_BLOCK = 2800
        self.CLEAR = 1600

        self.SEEN = 600
        self.LOST = 150

        self.RAW_BAND = 350
        self.PASS_MM = 140.0
        self.REJOIN_MM = 25.0

        self.reset()

    def set_path(self, path):

        self.motion.set_path(path)
        self.reset()

    def reset(self):

        self.motion.reset()

        self.mode = "FOLLOW_PATH"
        self.kind = 0

        self.away = 1
        self.wall_sensor = 4

        self.wall_seen = False
        self.wall_known = False
        self.adjusting = False
        self.left_path = False

        self.hit_progress = 0.0
        self.path_progress = 0.0
        self.dist_from_path = 0.0
        self.path_heading = 0.0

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

    def stop(self):

        self.mode = "IDLE"

        return 0.0, 0.0, self.mode

    def _start_avoid(self, prox):

        if self.mode == "FOLLOW_PATH":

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
        self.count = 0
        self.kind = 0

        self.mode = "CLEAR_FRONT"

    def _follow(self, side, heading):

        self.mode = "FOLLOW_WALL"

        self.lost = 0
        self.travel = 0.0

        self.wall_known = False
        self.adjusting = False

        self.filtered = side
        self.reference = side

        self.sample_raw = side
        self.sample_heading = heading
        self.sample_travel = 0.0

        self.tangent = heading

    def step(self, pose, prox, dt, wheel_speeds):

        pose = np.asarray(pose, dtype=float)
        prox_values = np.asarray(prox, dtype=float)
        wheels = np.asarray(wheel_speeds, dtype=float)

        if pose.shape != (3,) or prox_values.shape != (7,) or wheels.shape != (2,):
            raise ValueError("Expected pose[3], prox[7], wheel_speeds[2]")

        if not all(np.all(np.isfinite(a)) for a in (pose, prox_values, wheels)):
            raise ValueError("Non-finite sensor or pose data")

        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive seconds")

        if self.mode == "IDLE" or self.mode == "DONE":
            return 0.0, 0.0, self.mode

        prox = [int(value) for value in prox_values]
        heading = float(pose[2])

        self.travel += self.motion.distance_traveled(wheels, dt)

        self.dist_from_path, self.path_progress, self.path_heading, reached = self.motion.path_info(pose)

        front = max(prox[1:4])
        side = prox[self.wall_sensor]

        v, omega = 0.0, 0.0

        if self.mode == "FOLLOW_WALL" or self.mode == "PASS_EDGE":

            if self.dist_from_path > self.REJOIN_MM:
                self.left_path = True

            elif self.left_path and self.path_progress >= self.hit_progress and front < self.CLEAR:
                self.target_heading = self.path_heading
                self.mode = "ALIGN_PATH"

        if self.mode == "FOLLOW_PATH" or self.mode == "SEEK_PATH":

            if reached:
                self.mode = "DONE"

            elif max(prox[:5]) >= self.APPROACH:
                self._start_avoid(prox)

            else:
                v, omega = self.motion.follow_path(pose, self.path_progress, slow=self.mode == "SEEK_PATH")

                if self.mode == "SEEK_PATH":

                    if self.dist_from_path <= self.REJOIN_MM and self.path_progress >= self.hit_progress and front < self.CLEAR:
                        self.mode = "FOLLOW_PATH"

        elif self.mode == "CLEAR_FRONT":

            if side >= self.SEEN:
                self.wall_seen = True

            if front >= self.CLEAR:
                self.count = 0
                v, omega = self.motion.command(0, self.away * 60)

            else:
                self.count += 1

                if self.count >= 3:
                    self._follow(side, heading)

                    if self.wall_seen and side <= self.LOST:
                        self.pass_distance = self.PASS_MM
                        self.pass_heading = heading
                        self.mode = "PASS_EDGE"

        elif self.mode == "TURN_CORNER":

            v, omega, aligned = self.motion.rotate_to(self.target_heading, heading)

            if not aligned:
                self.count = 0

            else:
                self.count += 1

                if self.count >= 3:
                    self.wall_seen = False
                    self._follow(side, heading)

        elif self.mode == "FOLLOW_WALL":

            if front >= self.FRONT_BLOCK:
                self._start_avoid(prox)

            else:

                if not self.wall_seen and side >= self.SEEN:
                    self.filtered = side
                    self.sample_raw = side
                    self.sample_heading = heading
                    self.sample_travel = self.travel
                    self.wall_seen = True

                if not self.wall_seen:

                    v, omega = self.motion.follow_heading(self.tangent, heading)

                    if self.travel >= 60.0:
                        v, omega = 0.0, 0.0

                        if self.kind == 0:
                            self.pass_distance = max(self.PASS_MM - self.travel, 0.0)
                            self.pass_heading = heading
                            self.travel = 0.0
                            self.mode = "PASS_EDGE"

                        else:
                            self.mode = "SEEK_PATH"

                elif side <= self.LOST:

                    self.lost += 1

                    if self.lost >= 3:
                        self.pass_distance = self.PASS_MM
                        self.pass_heading = heading
                        self.travel = 0.0
                        self.mode = "PASS_EDGE"

                else:

                    self.lost = 0

                    old = self.filtered
                    self.filtered = (3 * self.filtered + side) // 4
                    change = self.filtered - old

                    if not self.wall_known:

                        self.tangent = heading

                        push = max(
                            math.trunc((self.filtered - self.APPROACH) / 25),
                            math.trunc((change - 30) / 4),
                        )

                        push = max(0, min(push, 35))

                        v, omega = self.motion.wall_correction(self.away, push)

                        error = self.motion.angle_error(heading, self.sample_heading)

                        if push == 0 and side >= self.SEEN and abs(self.filtered - self.sample_raw) <= 200 and abs(error) <= 910:

                            if self.travel - self.sample_travel >= 25.0:
                                self.wall_known = True
                                self.reference = self.filtered
                                self.tangent = heading

                        else:
                            self.sample_raw = self.filtered
                            self.sample_heading = heading
                            self.sample_travel = self.travel

                    elif self.filtered > self.reference + self.RAW_BAND:

                        push = (self.filtered - self.reference - self.RAW_BAND) // 20

                        v, omega = self.motion.wall_correction(self.away, push)

                        self.adjusting = True

                    else:

                        if self.adjusting:
                            self.tangent = heading
                            self.adjusting = False

                        v, omega = self.motion.follow_heading(self.tangent, heading)

        elif self.mode == "PASS_EDGE":

            if front >= self.FRONT_BLOCK:
                self._start_avoid(prox)

            elif side >= self.SEEN:
                self.wall_seen = True
                self._follow(side, heading)

            elif self.travel >= self.pass_distance:

                if self.wall_known:
                    self.target_heading = self.motion.corner_heading(self.pass_heading, self.away)
                    self.kind = 3
                    self.count = 0
                    self.mode = "TURN_CORNER"

                else:
                    self.mode = "SEEK_PATH"

            else:
                v, omega = self.motion.follow_heading(self.pass_heading, heading, base=80, max_corr=25)

        elif self.mode == "ALIGN_PATH":

            if front >= self.CLEAR or self.dist_from_path > self.REJOIN_MM:
                self.left_path = False
                self._start_avoid(prox)

            else:
                v, omega, aligned = self.motion.rotate_to(self.target_heading, heading)

                if aligned:
                    self.left_path = False
                    self.mode = "FOLLOW_PATH"

        else:
            raise RuntimeError("Unknown local navigation mode")

        return v, omega, self.mode

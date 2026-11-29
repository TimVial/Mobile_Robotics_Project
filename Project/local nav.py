import math
import numpy as np


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def clip(value, lower, upper):
    return max(lower, min(value, upper))


class Local:

    def __init__(self, path, speed_factor=0.3375, wheel_base=95.0):

        self.speed_factor = float(speed_factor)
        self.wheel_base = float(wheel_base)

        if self.speed_factor <= 0 or self.wheel_base <= 0:
            raise ValueError("Invalid motor calibration")

        self.APPROACH = 3200
        self.FRONT_BLOCK = 2800
        self.CLEAR = 1600

        self.SEEN = 600
        self.LOST = 150

        self.RAW_BAND = 350
        self.PASS_MM = 140.0
        self.REJOIN_MM = 25.0

        self.lookahead = 80.0
        self.goal_tolerance = 20.0

        self.travel_factor = 0.3482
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

    def _project(self, position):

        if len(self.path) == 1:
            delta = self.path[0] - position

            return (
                float(np.linalg.norm(delta)),
                0.0,
                math.atan2(delta[1], delta[0]),
            )

        t = np.sum(
            (position - self.path[:-1]) * self.vectors,
            axis=1,
        )

        t = np.clip(t / self.lengths**2, 0.0, 1.0)

        projections = self.path[:-1] + t[:, None] * self.vectors
        distances = np.linalg.norm(projections - position, axis=1)

        i = int(np.argmin(distances))

        progress = self.arc[i] + t[i] * self.lengths[i]

        j = min(
            int(np.searchsorted(self.arc, progress, side="right") - 1),
            len(self.vectors) - 1,
        )

        heading = math.atan2(
            self.vectors[j, 1],
            self.vectors[j, 0],
        )

        return float(distances[i]), float(progress), heading

    def _path_point(self, progress):

        if len(self.path) == 1:
            return self.path[0]

        progress = clip(progress, 0.0, self.arc[-1])

        i = min(
            int(np.searchsorted(self.arc, progress, side="right") - 1),
            len(self.vectors) - 1,
        )

        t = (progress - self.arc[i]) / self.lengths[i]

        return self.path[i] + t * self.vectors[i]

    def _angle_error(self, target, heading):

        error = int(round(wrap(target - heading) * self.angle_units))

        if error == -32768:
            error = 32767

        return error

    def _rotate(self, target, heading):

        error = self._angle_error(target, heading)
        corr = 0

        if abs(error) > 546:

            corr = math.trunc(error / 50)

            if error > 0:
                corr = clip(corr, 40, 100)
            else:
                corr = clip(corr, -100, -40)

        return corr, error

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

        if (
            pose.shape != (3,)
            or prox_values.shape != (7,)
            or wheels.shape != (2,)
        ):
            raise ValueError("Expected pose[3], prox[7], wheel_speeds[2]")

        if not all(
            np.all(np.isfinite(a))
            for a in (pose, prox_values, wheels)
        ):
            raise ValueError("Non-finite sensor or pose data")

        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive seconds")

        if self.mode == "IDLE" or self.mode == "DONE":
            return 0.0, 0.0, self.mode

        prox = [int(value) for value in prox_values]

        position = pose[:2]
        heading = float(pose[2])

        self.travel += (
            0.5 * float(wheels.sum()) * self.travel_factor * dt
        )

        (self.dist_from_path, self.path_progress, self.path_heading) \
            = self._project(position)

        front = max(prox[1:4])
        side = prox[self.wall_sensor]

        base = 0
        corr = 0

        # Provjera povratka tokom pracenja zida i prolaska ivice.
        if self.mode == "FOLLOW_WALL" or self.mode == "PASS_EDGE":

            if self.dist_from_path > self.REJOIN_MM:
                self.left_path = True

            elif (
                self.left_path
                and self.path_progress >= self.hit_progress
                and front < self.CLEAR
            ):
                self.target_heading = self.path_heading
                self.mode = "ALIGN_PATH"



        if self.mode == "FOLLOW_PATH" or self.mode == "SEEK_PATH":

            if np.linalg.norm(self.path[-1] - position) < self.goal_tolerance:
                self.mode = "DONE"

            elif max(prox[:5]) >= self.APPROACH:
                self._start_avoid(prox)

            else:
                target = self._path_point(
                    self.path_progress + self.lookahead
                )

                target_heading = math.atan2(
                    target[1] - position[1],
                    target[0] - position[0],
                )

                corr, error = self._rotate(target_heading, heading)

                if abs(error) < 5461:
                    base = 120 - abs(error) // 70

                if self.mode == "SEEK_PATH":

                    base = min(base, 60)

                    if (
                        self.dist_from_path <= self.REJOIN_MM
                        and self.path_progress >= self.hit_progress
                        and front < self.CLEAR
                    ):
                        self.mode = "FOLLOW_PATH"

        elif self.mode == "CLEAR_FRONT":

            if side >= self.SEEN:
                self.wall_seen = True

            if front >= self.CLEAR:
                self.count = 0
                corr = self.away * 60

            else:
                self.count += 1

                if self.count >= 3:

                    self._follow(side, heading)

                    if self.wall_seen and side <= self.LOST:
                        self.pass_distance = self.PASS_MM
                        self.pass_heading = heading
                        self.mode = "PASS_EDGE"

        elif self.mode == "TURN_CORNER":

            corr, _ = self._rotate(self.target_heading, heading)

            if corr != 0:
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

                    base = 60

                    error = self._angle_error(self.tangent, heading)
                    corr = clip(math.trunc(error / 80), -15, 15)

                    if self.travel >= 60.0:

                        base = corr = 0

                        if self.kind == 0:

                            self.pass_distance = max(
                                self.PASS_MM - self.travel,
                                0.0,
                            )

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

                    base = 60

                    if not self.wall_known:

                        self.tangent = heading

                        push = max(
                            math.trunc(
                                (self.filtered - self.APPROACH) / 25
                            ),
                            math.trunc((change - 30) / 4),
                        )

                        push = clip(push, 0, 35)

                        corr = self.away * push
                        base = 60 - (60 * push) // 35

                        error = self._angle_error(
                            heading,
                            self.sample_heading,
                        )

                        if (
                            push == 0
                            and side >= self.SEEN
                            and abs(self.filtered - self.sample_raw) <= 200
                            and abs(error) <= 910
                        ):
                            if self.travel - self.sample_travel >= 25.0:

                                self.wall_known = True
                                self.reference = self.filtered
                                self.tangent = heading

                        else:
                            self.sample_raw = self.filtered
                            self.sample_heading = heading
                            self.sample_travel = self.travel

                    elif self.filtered > self.reference + self.RAW_BAND:

                        push = clip(
                            (
                                self.filtered
                                - self.reference
                                - self.RAW_BAND
                            ) // 20,
                            0,
                            35,
                        )

                        corr = self.away * push
                        base = 60 - (60 * push) // 35

                        self.adjusting = True

                    else:

                        if self.adjusting:
                            self.tangent = heading
                            self.adjusting = False

                        error = self._angle_error(
                            self.tangent,
                            heading,
                        )

                        corr = clip(math.trunc(error / 80), -15, 15)

        elif self.mode == "PASS_EDGE":

            if front >= self.FRONT_BLOCK:
                self._start_avoid(prox)

            elif side >= self.SEEN:
                self.wall_seen = True
                self._follow(side, heading)

            elif self.travel >= self.pass_distance:

                if self.wall_known:

                    self.target_heading = wrap(
                        self.pass_heading - self.away * math.pi / 2
                    )

                    self.kind = 3
                    self.count = 0
                    self.mode = "TURN_CORNER"

                else:
                    self.mode = "SEEK_PATH"

            else:

                error = self._angle_error(
                    self.pass_heading,
                    heading,
                )

                corr = clip(math.trunc(error / 80), -25, 25)
                base = 80

        elif self.mode == "ALIGN_PATH":

            if (
                front >= self.CLEAR
                or self.dist_from_path > self.REJOIN_MM
            ):
                self.left_path = False
                self._start_avoid(prox)

            else:

                corr, _ = self._rotate(
                    self.target_heading,
                    heading,
                )

                if corr == 0:
                    self.left_path = False
                    self.mode = "FOLLOW_PATH"

        else:
            raise RuntimeError("Unknown local navigation mode")

        v = float(base * self.speed_factor)

        omega = float(
            2.0 * corr * self.speed_factor / self.wheel_base
        )

        return v, omega, self.mode













































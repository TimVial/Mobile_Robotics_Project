from local_nav import Local
from motion_control import MotionController
from nav import global_navigation


REPLAN_MM = 100

AVOIDANCE_MODES = (
    "CLEAR_FRONT",
    "FOLLOW_WALL",
    "PASS_EDGE",
    "TURN_CORNER",
    "SEEK_PATH",
    "ALIGN_PATH",
)


class Navigator:

    def __init__(self, grid, pose, goal):

        self.grid, self.goal = grid, goal
        self.plan(pose)

    @property
    def avoiding(self):
        return self.state in AVOIDANCE_MODES

    def plan(self, pose):

        self.path = global_navigation(self.grid, pose[:2], self.goal)

        self.motion = MotionController(self.path) if self.path else None
        self.local = Local(self.motion) if self.motion is not None else None

        self.state = "PATH PLANNED" if self.path else "NO PATH"

    def step(self, pose, prox, speeds, dt):

        if self.local is None:
            return 0, 0

        v, omega, self.state = self.local.step(pose, prox, dt, speeds)

        targets = self.motion.to_targets(v, omega)

        if self.state == "FOLLOW_PATH" and self.local.dist_from_path > REPLAN_MM:
            self.plan(pose)

        return targets

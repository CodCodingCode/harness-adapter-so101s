"""CaP-X (capgym/cap-x) on the SO-101 twin: a low-level env, a 5-DoF RGB-only API, and a task.

No CaP-X file is edited. Importing this module registers:
  - low-level env  ``so101_twin_pick_place`` (CaP-X BaseEnv over So101Twin)
  - API            ``So101Api`` (5-DoF, RGB-only; its docstrings become the LLM's API prompt)
and defines the task class ``So101PickPlaceCodeEnv``. Configs: harness-adapter-so101s/so101_adapter/integrations/capx_configs/.

    python -m capx.envs.launch --config-path <this repo>/so101_adapter/integrations/capx_configs/so101_pick_place_oracle.yaml

The Franka APIs are not reused on purpose: they need depth (Contact-GraspNet, point clouds), seven joints
and full 6-DoF IK. ``So101Api`` is a thin CaP-X face on the harness-neutral Toolkit (so101_adapter.tools), so
its backends follow the toolkit settings: SO101_SEGMENTER (color | sam3 | auto), SO101_DEPTH (none | da3),
SO101_GRASPER (top-down | contact-graspnet), SO101_IK (dls | pyroki). The defaults need no model servers.
"""

from __future__ import annotations

import numpy as np

from capx.envs.base import BaseEnv, register_env
from capx.envs.tasks.base import CodeExecutionEnvBase
from capx.integrations.base_api import ApiBase, register_api

from ..tools import Toolkit, TwinRobot
from ..twin import ARMS, So101Twin


class So101CapxEnv(BaseEnv):
    """CaP-X low-level env over the calibrated twin. Observation keys follow CaP-X's camera layout
    (``<camera>.images.rgb``, ``intrinsics``, ``pose_mat``), without ``images.depth``: there is no depth sensor."""

    def __init__(self, task: str = "pick_place", privileged: bool = False, enable_render: bool = True,
                 viser_debug: bool = False, max_steps: int = 20000, control_hz: int = 50, placement: str = "wide",
                 video_every: int = 5, twin_factory=None, task_arm: str = "left"):
        """``twin_factory(control_hz)``: a prepared twin (real-rig scenes); ``task_arm``: the arm the API drives."""
        super().__init__()
        self.twin = twin_factory(control_hz) if twin_factory else So101Twin(task, control_hz=control_hz)
        self.task_arm = task_arm
        self.privileged, self.enable_render, self.viser_debug = privileged, enable_render, viser_debug
        self.max_steps = max_steps
        self.placement = placement
        self.video_every = video_every
        self._sim_step_count = 0
        self._recording, self._wrist, self._frames, self._wrist_frames = False, False, [], []

    # ---- gymnasium / BaseEnv
    def reset(self, *, seed=None, options=None):
        self.twin.reset(seed=0 if seed is None else int(seed), placement=self.placement)
        self._sim_step_count = 0
        return self.get_observation(), {"task": self.twin.task.language}

    def step(self, action):
        """Action: 12 numbers, [left 5 joints (rad), left gripper 0..1, right 5 joints, right gripper]."""
        a = np.asarray(action, float).reshape(2, 6)
        for arm, row in zip(ARMS, a):
            self.twin.command(arm, row[:5], float(row[5]))
        self._step_once()
        reward = self.compute_reward()
        return self.get_observation(), reward, reward == 1.0, self._sim_step_count >= self.max_steps, {}

    def get_observation(self) -> dict:
        obs = {}
        for name in self.twin.camera_names:
            cam = self.twin.camera(name)
            obs[name] = {"images": {"rgb": self.twin.render(name)}, "intrinsics": cam.K,
                         "distortion": cam.dist, "pose_mat": cam.world_from_camera}
        obs["robot_joint_pos"] = np.concatenate([np.r_[self.twin.q(a), self.twin.gripper_opening(a)] for a in ARMS])
        obs["robot_cartesian_pos"] = np.concatenate([self.twin.arm_state(a).tool_position for a in ARMS])
        if self.privileged:
            obs["object_poses"] = {o.name: self.twin.object_pose(o.name)[0] for o in self.twin.task.objects}
        return obs

    def compute_reward(self) -> float:
        return 1.0 if self.task_completed() else 0.0

    def task_completed(self) -> bool:
        return self.twin.task_success()

    # ---- duck-typed helpers CaP-X's APIs and trial loop use
    def _step_once(self) -> None:
        self.twin.step()
        self._sim_step_count += 1
        if self._recording and self._sim_step_count % self.video_every == 0:
            self._frames.append(self.twin.render("overhead"))
            if self._wrist:
                self._wrist_frames.append(self.twin.render(f"{self.task_arm}_wrist"))

    def move_to_joints_blocking(self, joints, *, tolerance: float = 0.02, max_steps: int = 400, arm: str | None = None):
        arm = arm or self.task_arm
        self.twin.command(arm, joints)
        for _ in range(max_steps):
            self._step_once()
            if np.max(np.abs(self.twin.q(arm) - np.asarray(joints))) < tolerance:
                return True
        return False

    def _set_gripper(self, fraction: float, arm: str | None = None) -> None:
        self.twin.command(arm or self.task_arm, gripper=float(fraction))

    def render(self, mode: str = "rgb_array"):
        return self.twin.render("overhead")

    def render_wrist(self):
        return self.twin.render(f"{self.task_arm}_wrist")

    def enable_video_capture(self, enabled: bool = True, *, clear: bool = False, wrist_camera: bool = False):
        self._recording, self._wrist = bool(enabled), bool(wrist_camera)
        if clear:
            self._frames, self._wrist_frames = [], []

    def get_video_frames(self, *, clear: bool = False):
        frames = list(self._frames)
        if clear:
            self._frames = []
        return frames

    def get_video_frame_count(self) -> int:
        return len(self._frames)

    def get_video_frames_range(self, start: int, end: int):
        return list(self._frames[start:end])

    def close(self):
        self.twin.close()


class So101Api(ApiBase):
    """SO-101 tools for generated code: two 5-DoF arms, RGB cameras only (no depth).

    Every function delegates to the harness-neutral Toolkit (so101_adapter.tools) over the twin; this class only
    keeps CaP-X's names, defaults (``arm`` = the task arm) and its raise-on-failure style."""

    def __init__(self, env: So101CapxEnv):
        super().__init__(env)
        self._kit = None

    @property
    def twin(self) -> So101Twin:
        return self._env.twin

    @property
    def kit(self) -> Toolkit:
        if self._kit is None or self._kit.robot.twin is not self.twin:
            self._kit = Toolkit.from_env(TwinRobot(self.twin), objects=Toolkit.objects_from_task(self.twin.task))
        return self._kit

    def _arm(self, arm: str | None) -> str:
        return arm or self._env.task_arm

    def functions(self) -> dict:
        return {"get_task": self.get_task, "look": self.look, "locate_object": self.locate_object,
                "plan_grasps": self.plan_grasps, "move_to": self.move_to, "open_gripper": self.open_gripper,
                "close_gripper": self.close_gripper, "go_home": self.go_home,
                "get_tool_position": self.get_tool_position}

    def get_task(self) -> dict:
        """Return the task: {"instruction": str, "objects": [{"name", "kind", "color", "size_m"}], "arms": ["left", "right"]}.
        Positions are world metres: table top z = 0, +y away from the arm bases. ``task_arm`` is the arm the other
        tools move by default."""
        t = self.twin.task
        return {"instruction": t.language, "arms": list(ARMS), "task_arm": self._env.task_arm,
                "objects": [{"name": o.name, "kind": o.kind, "color": o.color, "size_m": o.size_m} for o in t.objects]}

    def look(self) -> None:
        """Move both arms out of the overhead camera's view. Call before locate_object: at home the arms
        hide about half of the table from the overhead camera."""
        self.kit.look()

    def locate_object(self, name: str) -> dict:
        """Find a task object with the RGB cameras (no depth sensor: colour mask + calibrated camera geometry,
        ~1 mm accurate when unoccluded). Returns {"position": [x, y, z] (centre, m), "yaw_deg": float
        (footprint yaw, cubes in [-45, 45)), "size_m": [w, l, h]}. Raises ValueError if it cannot be seen."""
        try:
            loc = self.kit.locate(name)
        except ValueError as err:
            raise ValueError(f"{err}. Try look() first.") from None
        return {"position": loc["position"], "yaw_deg": loc["yaw_deg"], "size_m": loc["size_m"]}

    def plan_grasps(self, name: str, arm: str | None = None) -> list:
        """Grasps for a task object that ``arm`` can reach, best first: [{"position": [x, y, z], "pitch_deg",
        "yaw_deg", "width_m", "score"}]. Pass position / yaw_deg / pitch_deg straight to move_to.
        Raises ValueError with the reasons if there are none."""
        return self.kit.plan_grasps(name, arm=self._arm(arm))

    def move_to(self, position, yaw_deg: float | None = None, pitch_deg: float = 90.0, z_offset: float = 0.0,
                arm: str | None = None) -> None:
        """Move the tool point (between the fingertips) to ``position`` + [0, 0, z_offset] (m).

        The arm has 5 joints, so a target is 5-DoF, not a full 6-DoF pose: ``pitch_deg`` is the fingers'
        angle below horizontal (90 = straight down, the default; lower values reach further), ``yaw_deg``
        the world yaw of the jaw opening axis (None = whatever is easiest; for a cube with yaw t, use t or
        t + 90 so the jaws close across its faces). Moves in a straight line in 3 segments.
        Raises ValueError if the pose is unreachable (the message says by how much) or the arm stops short."""
        x, y, z = np.asarray(position, float).reshape(3) + [0.0, 0.0, float(z_offset)]
        self.kit.move_tool(self._arm(arm), x, y, z, pitch_deg=float(pitch_deg), yaw_deg=yaw_deg)

    def open_gripper(self, arm: str | None = None) -> None:
        """Open the gripper fully."""
        self.kit.gripper(self._arm(arm), 1.0)

    def close_gripper(self, arm: str | None = None) -> bool:
        """Close the gripper. Returns True if it stopped on something (an object is between the jaws)."""
        return self.kit.gripper(self._arm(arm), 0.0)["opening"] > 0.04

    def go_home(self, arm: str | None = None) -> None:
        """Return the arm to its home posture."""
        self.kit.home(self._arm(arm))

    def get_tool_position(self, arm: str | None = None) -> list:
        """Current tool point position [x, y, z] in metres."""
        return self.kit.get_state()[self._arm(arm)]["tool_xyz_m"]


PROMPT = """
You are controlling the left arm of a two-arm SO-101 robot (5 joints per arm, parallel-jaw gripper) with the
APIs described below. There is no depth camera: objects are located from RGB images.
Goal: put the red cube on the green disk.
You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) below are already imported to the environment. If you want to use numpy, you need to import it explicitly.
"""

ORACLE_CODE = """
look()
cube = locate_object("red cube")
disk = locate_object("green disk")
x, y, z = cube["position"]
yaw = cube["yaw_deg"]
open_gripper()
move_to([x, y, z], yaw_deg=yaw, z_offset=0.06)
move_to([x, y, z - 0.004], yaw_deg=yaw)
held = close_gripper()
print("holding:", held)
move_to([x, y, z], yaw_deg=yaw, z_offset=0.06)
dx, dy, _ = disk["position"]
for pitch in (90, 75, 60):
    try:
        move_to([dx, dy, z], pitch_deg=pitch, z_offset=0.06)
        break
    except ValueError as err:
        print("retrying with a tilted approach:", err)
move_to([dx, dy, z + 0.01], pitch_deg=pitch)
open_gripper()
move_to([dx, dy, z], pitch_deg=pitch, z_offset=0.06)
"""



class So101PickPlaceCodeEnv(CodeExecutionEnvBase):
    """CaP-X code environment: SO-101 twin, put the red cube on the green disk."""

    prompt = PROMPT
    oracle_code = ORACLE_CODE


register_env("so101_twin_pick_place", lambda privileged=False, enable_render=True, viser_debug=False:
             So101CapxEnv("pick_place", privileged=privileged, enable_render=enable_render, viser_debug=viser_debug))
register_api("So101Api", So101Api)

__all__ = ["So101Api", "So101CapxEnv", "So101PickPlaceCodeEnv"]

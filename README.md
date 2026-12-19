# harness-adapter-so101s

One SO-101 backend that three robot harnesses share: NVIDIA **ASPIRE**, **CaP-X**, and the
**Async-based** runner. Each harness drives the same calibrated two-arm twin, uses 5-DoF kinematics
(no 6-DoF pose encoding), and sees through RGB cameras only (no depth sensor).

```
                         so101_adapter (core + tools: imports no harness)
   twin.py         the calibrated twin (robots/sim/so101_sim, imported in place)
   kinematics.py   Pose5D(position, pitch_deg, yaw_deg) + 5-DoF IK/FK
   perception.py   calibrated cameras, colour masks, depth-free localization (silhouette carving)
   depth.py        Depth Anything 3 geometry (undistort, table fit, point clouds)
   grasps.py       Contact-GraspNet -> 5-DoF SO-101 grasps
   tools/          THE PORTABLE LAYER: one Robot interface, swappable backends, neutral tool specs
     robot.py        Robot protocol; TwinRobot          (realrun/station_robot.py: StationRobot = real arms)
     segment.py      ColorSegmenter | Sam3Segmenter (own HTTP client) | AutoSegmenter
     depth.py        DA3Depth | DA2Depth, wrist-scan point clouds
     grasp.py        TopDownGrasper | ContactGraspNetGrasper
     ik.py           DlsIK | PyrokiIK (collision-aware)
     toolkit.py      Toolkit: look / segment / locate / plan_grasps / solve_ik / move_tool / gripper / ...
     spec.py         ToolSpec -> Anthropic tools, OpenAI functions, Python API doc, dispatch
        |                       |                          |
 integrations/aspire.py  integrations/capx.py  integrations/async_based.py      <- thin ports, one per harness
 providers over tools    So101Api over Toolkit TwinSim + TwinIK + CameraTracker
```

## The toolkit: port any harness to the SO-101

Every capability is a harness-neutral tool in `so101_adapter.tools`. A harness port only translates; it never
re-implements perception, grasping or IK, and nothing under `tools/` imports a harness (a test checks this).

```python
from so101_adapter.tools import Toolkit, TwinRobot
kit = Toolkit.from_env(TwinRobot(twin))       # or StationRobot(executor) for the real arms
kit.look(); kit.locate("red cube"); kit.plan_grasps("red cube", arm="left")
kit.move_tool("left", x, y, z, pitch_deg=90, yaw_deg=30); kit.gripper("left", 0.0)

specs = kit.specs()                            # name, description, JSON schema, fn
[s.anthropic() for s in specs]                 # tool-calling agents
[s.openai() for s in specs]                    # OpenAI-style function calling
python_api_doc(specs); namespace(specs)        # code-writing harnesses (prompt text + exec globals)
```

Backends are chosen by settings, not by the harness (the old `CAP_HARNESS_SO101_*` names still work for ASPIRE):

| Setting           | Values                                    | Default    | Needs                                     |
| ----------------- | ----------------------------------------- | ---------- | ----------------------------------------- |
| `SO101_SEGMENTER` | `color`, `sam3`, `auto` (colour if named) | `color`    | `sam3`: a SAM3 service (`SO101_SAM3_URL`) |
| `SO101_DEPTH`     | `none`, `da3`, `da3-single`, `da2`        | `none`     | torch + depth_anything_3 (`.venv-vision`) |
| `SO101_GRASPER`   | `top-down`, `contact-graspnet`            | `top-down` | `CONTACT_GRASPNET_ROOT` + a depth model   |
| `SO101_IK`        | `dls`, `pyroki`                           | `dls`      | pyroki + JAX                              |

- **SAM3** is spoken to over HTTP with its wire format (`/segment`, `/segment_point`), with no ASPIRE code. Any
  server implementing it works, for example ASPIRE's `python -m cap_harness.providers.sam3.service --port 8114`.
- **Contact-GraspNet** is found through `CONTACT_GRASPNET_ROOT`, or as an installed `contact_graspnet_pytorch`
  package. It is not bundled, because its licence is NVIDIA non-commercial. ASPIRE's
  `third_party/contact_graspnet_pytorch` is one copy you can point at.
- **With a depth model**, `plan_grasps` carves an estimate, then hovers the nearer arm's wrist camera at 5 points
  over the object. This moves the arm. The posed views give a metric cloud.

### Porting a new harness

1. **Pick the robot.** Use `TwinRobot(twin)` for the sim, or `StationRobot(executor)` for the real arms. A new
   backend implements the `Robot` protocol in `tools/robot.py` (11 methods).
2. **Expose the tools in the harness's own shape**, delegating every call to the `Toolkit`:
   - LLM tool-calling: `s.anthropic()` / `s.openai()` plus `call(specs, name, args)`.
   - Code-as-policy: `python_api_doc(specs)` for the prompt, `namespace(specs)` for exec.
   - Provider-style (like ASPIRE): one small class per provider. See `integrations/aspire.py`.
3. **Map errors.** Toolkit refusals are `ValueError`s carrying the reason; turn them into the harness's own error
   type.
4. **Add the harness's reference program to `tests/`.** A port is done when it passes on the twin.

`integrations/capx.py` is the shortest example: `So101Api` keeps CaP-X's function names, and each one is a single
toolkit call.

## The design choices

- **The twin.** `robots/sim/so101_sim` is the source of truth for the rig: the 2026-11-13 camera refit,
  the servo dynamics fitted to the real arms, and joint offsets. It is imported in place, not copied, so a
  recalibration there reaches all three harnesses. If it moves, set `SO101_SIM_ROOT` to the folder that
  contains `so101_sim/`.
  - The real rig's joint ranges are applied by default (`so101_real_ranges.json`). For example, the left
    wrist roll stops at 103°.
  - **Servo assist.** The fitted servos are soft: kp is about 20–27 on the lift and elbow, and friction is
    about 0.3 N·m. A bare joint target sags 5–10 mm at the tool. `servo_assist="gravity+integral"` (the
    default) adds the model's gravity torque / kp plus a small clamped integral term, as a controller on
    the station side would. Pass `None` for raw servos.
  - **Real wrist camera hardware** (`wrist_mount.py`). so101_sim builds the arms from the Menagerie
    SO-101, whose wrist camera is a stand-in: two 3 mm collision plates down by the fingers. The twin swaps
    in the real rig's TheRobotStudio 32×32 bracket and InnoMaker U20CAM module, which stick out about 7 cm
    behind the gripper. The bracket gets four collision boxes and the module collides as its mesh hull, so
    contact checks and the PyRoki collision spheres see them. Mass and the calibrated wrist camera are
    unchanged. Nothing in so101_sim is edited: the swap hooks its per-arm build. The geometry is ported
    from rl-pinch's `wrist_camera.py`; `SO101_WRIST_MOUNT=menagerie` restores the stand-in. so101_sim draws
    both wrist mounts in geom group 5, which is hidden by default, so turn on `opt.geomgroup[5]` to see them
    in a free-camera render (see `examples/media/wrist_mount_before_after.png`).
  - **Swappable grippers** (`so101_adapter/grippers`, profiles in [`grippers/`](grippers/README.md)). The
    gripper is a profile: a folder with `gripper.json` and STL files. `scripts/build_gripper.py` measures it
    and checks it in the twin and the station model. Select one with `SO101_GRIPPER` or
    `grippers/active.txt`. The default profile is `finray`, described next.
  - **Fin-Ray grippers** (profile `grippers/finray/`, builder `pi_sim`), on both real arms since 2026-12-02.
    The twin swaps the stock jaws for the Fin-Ray jaws and TPU blades from the sim repo's registered model
    (`robots/so101/sim/pi_sim_so101`, its rigid mode; the meshes are used in place because their licence
    says not to publish them).
    - **Right arm, mirror build:** the profile's `mirror_arms`. The gripper is mirrored in the gripper frame's
      x, in the twin and in the station model (`realrun/gripper.py`). The wrist camera is not mirrored.
    - **Gripper range:** −0.283 rad, where the blades meet, to 1.745 rad.
    - **Tool point:** the profile's `tool_point.twin`, the point the live agent already used.
    - **Right gripper at rest:** opened past about 35% at home, the mirrored moving jaw hits the right
      shoulder. The station's own model agrees (15–22 mm deep). So the idle right gripper rests at 25% open,
      and pick-and-place "released" means no jaw touches the cube, instead of both grippers more than 70%
      open.
    - **Tilted grasps:** the top-down grasp planner tilts to a pitch of 80° or 70° when straight down is just
      out of reach. With the Fin-Ray tool point, the right arm's hover above the rig's nominal cube spot is.
    - `SO101_GRIPPER=stock` restores the stock jaws.
- **5-DoF, not 6-DoF.** The arm cannot hold an arbitrary orientation. A target is
  `Pose5D(position, pitch_deg=90, yaw_deg=None)`:
  - `pitch_deg` is the finger angle below horizontal: 90 is straight down, and lower values reach further.
  - `yaw_deg` is the world yaw of the jaw axis, or `None` to leave it free.

  IK is damped least squares on that 5-row task. It respects joint limits and reports "unreachable, off by
  X mm" instead of hiding the error. A 6-DoF request whose approach axis leaves the arm's vertical plane is
  refused with the reason ("needs a 6th joint").

- **RGB only.** There are three cameras: `overhead`, `left_wrist` and `right_wrist`.
  - **How localization works:** a colour mask (or a SAM3 mask) is turned into 3D by silhouette carving
    against the table plane, using the object's known height. A table cell counts as object only if its
    vertical column projects inside the mask in every camera that sees it.
  - **Accuracy:** 0.3–1.5 mm in the twin, once the arm is out of view.
  - **Look first:** at home the arms hide about half the table from the overhead camera, so every harness
    gets a `look` posture that swings them outward (no contacts; measured on 8 of 8 layouts).

## Running each harness on the twin

### Async-based runner (no Async-based files edited)

```bash
python -m so101_adapter.integrations.async_based run --task sort3 --mode async --planner mock \
    [--twin-perception camera|privileged] [--twin-arm left|right]
```

Every `harness` flag works. Inside, `twin_backend()` swaps `Sim`, `IKSolver` and `SimTracker` in
`harness.runner` for the following:

- `TwinSim`: Async's cubes and trays built inside the twin, in Async's own frame, so `PLACES` and
  `TCP_IN_GRIPPER` keep their meaning. The unused arm parks out of view.
- `TwinIK`: same `solve`/`fk`/`IKResult`, with the 5-DoF solver at Async's TCP.
- `CameraTracker`: RGB-only. The overhead camera is primary and the wrist camera is the fallback. Measurements
  are gated against existing tracks, and the held object is skipped.

### ASPIRE: a fourth benchmark, `so101`

```bash
patches/apply_aspire.sh                 # once per ASPIRE checkout; idempotent
cap-harness run --benchmark so101 --suite so101 --task-id 0 --seed 1 \
    --program examples/aspire/pick_place_oracle.py --output-root outputs
```

Programs use ASPIRE's normal shared tools. SO-101 specifics:

- **Arms:** `primary` = left, `secondary` = right. Frame `world`.
- **Extensions:** `so101.grasp_pose(position, yaw_deg, pitch_deg)` builds a reachable Pose, and `so101.look()`.
- **Providers:** thin wrappers over the toolkit (`tools/`), so ASPIRE gets the same backends as every other harness.
  - grasp backend `so101-top-down` (toolkit `TopDownGrasper`). `SO101_GRASPER=contact-graspnet` also registers
    `so101-contact-graspnet`.
  - IK solver `so101` (toolkit `DlsIK`, pose only) by default
  - IK solver `pyroki` when PyRoki is installed: the same 5-DoF targets with collision costs
    ([pyroki_ik.py](so101_adapter/pyroki_ik.py)).
    - **Obstacles:** the table, the overhead-camera mount, the other arm at its current joints, and the
      straight joint path ASPIRE will execute from the start pose.
    - **How a program uses it:** pass `MotionStrategy(ik_solver="pyroki")` per call, or set
      `CAP_HARNESS_SO101_IK=pyroki` to make it the default.
    - **Model:** built from the twin's own MuJoCo model, so FK agrees to 0.2 µm. About 140 spheres per arm
      cover every collision geom, including the real wrist camera bracket and module.
    - **Install:** `uv pip install "pyroki @ git+https://github.com/chungmin99/pyroki.git@388e43e"`
      (the commit ASPIRE pins).
  - colour segmentation by default; `SO101_SEGMENTER=sam3` (or `auto`) switches to SAM3 through the toolkit's
    own client
- **No depth:** `depth_m` is all zeros. `mask_to_point_cloud` and `localize_object` place the mask in 3D
  through the adapter's carving hook.

`patches/aspire-so101.patch` (about 50 additive lines: contracts, registry, api, run, cli) registers the
embodiment. `patches/aspire-libero-init-states-fix.patch` is an unrelated upstream bug fix: every LIBERO
reset with saved init states crashed without it.

### CaP-X (no CaP-X files edited)

```bash
cd ../CaP-X
python -m capx.envs.launch --config-path ../harness-adapter-so101s/so101_adapter/integrations/capx_configs/so101_pick_place_oracle.yaml
python -m capx.envs.launch --config-path ../harness-adapter-so101s/so101_adapter/integrations/capx_configs/so101_pick_place.yaml \
    --model <model> --server-url <openai-compatible endpoint>     # LLM run: costs money per trial
```

- Importing `so101_adapter.integrations.capx` registers the low-level env `so101_twin_pick_place` and the
  API `So101Api`, and defines the task `So101PickPlaceCodeEnv`. The configs point at them through
  `_target_`.
- `So101Api` is a small 5-DoF, RGB-only tool set: `get_task`, `look`, `locate_object`,
  `move_to(position, yaw_deg, pitch_deg, z_offset)`, the gripper tools, `go_home` and
  `get_tool_position`. Its docstrings are the LLM's API prompt.
- No model servers are needed.
- CaP-X's launcher forces `MUJOCO_GL=egl`. This package corrects it: `SO101_MUJOCO_GL` overrides it
  (use `osmesa` under WSL), and on macOS it falls back to `cgl`.

## Real rig: Claude dry runs from the station page (localhost:8104)

The station page has a **Policy** selector: Dream-1 (unchanged), **ASPIRE · Claude** or **CaP-X · Claude**. The
change is in `C:\robot\real\monitor.html` only (`patches/station-monitor.html.patch`); `monitor.py` is not touched.
The station loads the page at startup.

`scripts/start_bridge.sh` starts the bridge and its perception servers. Nothing in the repo names a machine: with
`SO101_LAPTOP=<ssh host>` (plus `SO101_LAPTOP_PYTHON`, `SO101_LAPTOP_ROOT`, `SO101_WSL_USER`) in the gitignored
`.env`, it runs the stack on that Windows+WSL laptop through `scripts/laptop_start.py` and tunnels ports 8104–8106 to
localhost. Without `SO101_LAPTOP` it runs everything on the local machine.

What happens when you press **Start dry run** with ASPIRE or CaP-X selected:

1. The page starts an external run tagged `[aspire] <id>` or `[capx] <id>` (right arm, pause loop).
2. The bridge on the Mac answers only runs with those tags:
   ```bash
   cd harness/harness-adapter-so101s
   export ANTHROPIC_API_KEY=...      # in your own terminal; nothing here stores it
   .venv-capx/bin/python -m so101_adapter.realrun.bridge          # Sonnet 5.5, $10 total cap
   ```
3. **Scene.** The bridge reads the live overhead frame and finds the red cube with the rig's detector
   (`Async-based/harness/real/vision.py`). It takes the grey box pose from `rig_layout.json`, which is
   configured rather than detected, so the box must be there. Both arms start at the station's start pose.
4. **Planning.** Claude writes the program, with up to 3 rounds for ASPIRE and 2 for CaP-X:
   - **ASPIRE:** a program against ASPIRE's own tool reference, with iterative debugging.
   - **CaP-X:** CaP-X's prompt, API docs and code extraction.

   Each program runs in the twin, laid out like the real scene, inside a **sandbox with no network and no
   API key** (macOS `sandbox-exec`). It cannot reach the station, not even through the tunnel. The result
   goes back to Claude. While Claude plans, the bridge answers every station request with "hold".

5. **Streaming.** The best plan is sent 30 rows per request: the twin's joints become the station's hand
   poses through the station's own model (`rigmodel.py`). The station draws them and the arms do not move.
   At the end the bridge stops the run.

Checked without an LLM (`--llm mock` uses the reference programs in `examples/real/`):

- **Station model:** the station's IK follows every planned row within 0.2 mm.
- **Clearance:** at least 18 mm from the other arm, 8 mm from the box and 5 mm from the table.
- **Speed:** joints stay at or under 30°/s.
- **Sandbox:** a localhost request from inside fails with "Operation not permitted".

Limits:

- **Dry run only.** The page disables Live for these policies, and the bridge stops any tagged live run.
- **One task.** Only the red-cube-into-grey-box scene is set up. Other tasks, such as "uncap the marker",
  need their objects added to `real_scene.py`.
- **The cameras are read once,** at the start. Each framework's closed loop then runs in the twin.
- **Cost.** Every run is logged under `runs/real/<time>_<framework>/` (prompts, code, results, cost), and
  `runs/real/claude_spend.json` keeps the total against the cap.

## Measured (2026-12-02, no LLM calls anywhere)

| Harness     | Run                                                                                                                                           | Result                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| ----------- | --------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| core        | RGB-only localization, arm out of view, 12 layouts                                                                                            | 0.6 mm mean / 0.9 mm max error, yaw 0.8°                                                                                                                                                                                                                                                                                                                                                                                                                   |
| core        | reference pick-and-place, wide layouts                                                                                                        | 11/12                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| Async-based | mock planner, `pick_place` / `sort3` / `moving_tray` / `push`, privileged and camera, seeds 0–3 (2026-12-03, after harness-0d's sim refactor) | 6/8 task × perception cells, each 4/4 seeds; Async's own sim: 4/4 tasks. `push` (privileged): the shoved cube slides past the twin's gripper (natively it stops against it), so both scripted plans aim at a moving cube. `moving_tray` (camera): at Async's start pose the arm hides half the tray from the overhead camera, so it is first planned at its spec position. A replanning (LLM) planner is needed for both; the scripted mock has 1–2 plans. |
| ASPIRE      | `run_program --benchmark so101`, reference program, seeds 1–12                                                                                | 11/12, about 13 s per episode (2026-12-03). Seed 10 places the cube, then the final retreat misses its tolerance; the pre-toolkit provider fails it the same way.                                                                                                                                                                                                                                                                                          |
| toolkit     | `Toolkit(TwinRobot)` pick-and-place, seeds 0–3 (colour + carving + top-down + DLS)                                                            | 4/4, about 2 s per episode                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| toolkit     | DA3 wrist scan + Contact-GraspNet, seeds 0–3                                                                                                  | 0/4 usable grasps (the original `grasp_eval.py`: 2/4, 20 mm median height error). DA3 depth puts the cube about 2 cm off; with true depth the scan cloud is within 3 mm. Experimental.                                                                                                                                                                                                                                                                     |
| CaP-X       | `capx.envs.launch`, oracle config, 4 trials                                                                                                   | 4/4 task completed, reward 1.0                                                                                                                                                                                                                                                                                                                                                                                                                             |

`pytest tests/` runs the core plus each installed harness (each harness test skips when its harness is
absent). On this Mac: `.venv` has the core, Async-based and ASPIRE (10 passed); `.venv-capx` has the core
and CaP-X (1 passed).

## Environments

The adapter needs Python ≥ 3.10, MuJoCo ≥ 3.3 (developed on 4.1), and OpenCV < 5, because `so101_sim`
uses `cv2.undistortPointsIter`.

```bash
uv venv --python 3.12 .venv && VIRTUAL_ENV=.venv uv pip install -e ".[dev]" -e ../Async-based -e ../ASPIRE
```

CaP-X needs its own environment: its `capx.integrations` imports every Franka API (pyroki, JAX, open3d,
viser). On Linux, `uv sync` in CaP-X then `uv pip install -e ../harness-adapter-so101s`. On macOS its lock
does not resolve, so `.venv-capx` was built with CaP-X installed `--no-deps` plus its import-time
dependencies.

## Not done, on purpose

- **Real arms.** Everything here runs the twin. A separate session is building Async-based's
  station bridge (`Async-based/harness/real/`, dry runs only). Agents never start a live run.
- **LIBERO, robosuite and BEHAVIOR are not converted to SO-101.** They are benchmarks with their own
  robots (Panda, R1) and their own scenes. Porting them means a new robosuite robot model, and laying out
  every task again inside the SO-101's ~29 cm top-down reach. Their results would then no longer compare
  with the paper. The twin is added as a fourth benchmark instead.
- **Two-arm tasks.** Both arms are exposed everywhere (ASPIRE `secondary`, CaP-X `arm="right"`,
  Async `--twin-arm right`), but every task so far uses one arm.

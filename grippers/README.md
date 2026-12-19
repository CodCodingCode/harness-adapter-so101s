# Grippers

Each folder here describes one gripper for the SO-101 arms: a `gripper.json` and the gripper's STL files. Everything that depends on the gripper reads it from here:

- the sim twin: the shapes it draws, what it collides with, and how far the jaws close;
- the tool point that IK aims with;
- the station's arm model, which the live bridge uses for its table, object and arm-to-arm checks and for the jaw gap.

| Folder                  | What it is                                                                                                                                                                                    |
| ----------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `stock/`                | The stock SO-101 jaws.                                                                                                                                                                        |
| `finray/`               | The Fin-Ray jaws on our real arms, with the right arm as a mirror build. This is the default. Its meshes are licensed and live in the sim repo, so it only builds where that repo is present. |
| `example_long_fingers/` | A worked example: the stock jaws with 15 mm fingertip pads. Start from this one.                                                                                                              |

## Choosing the gripper

The code uses the first of these that's set:

1. the `SO101_GRIPPER` environment variable, set to a folder name here or a path to a folder anywhere;
2. the first line of `grippers/active.txt`, set to a folder name;
3. otherwise, `finray`.

To keep your profiles somewhere else, list those folders in `SO101_GRIPPERS_DIR`. Separate several with `:`.

## Adding your gripper

**1. Export your STLs in the stock frames.** On the SO-101, the fixed jaw is printed as part of the wrist block, `Wrist_Roll_Follower_SO101`. The moving jaw is its own part, `Moving_Jaw_SO101`. Most gripper remixes are modelled on top of those parts in CAD, so export each new part in the coordinates of the stock part it replaces. Millimetres or metres both work, because the scale is detected automatically. You can split a part into several STLs, for example a jaw body and a soft pad.

**2. Copy `example_long_fingers/` to a new folder and edit `gripper.json`:**

```json
{
  "name": "my_gripper",
  "description": "What it is, for the next person.",
  "license": "Where the meshes come from and what you may do with them.",
  "builder": "stl",
  "units": "mm",
  "parts": [
    { "name": "fixed_jaw", "on": "fixed", "mesh": "fixed_jaw.stl" },
    { "name": "moving_jaw", "on": "moving", "mesh": "moving_jaw.stl" },
    {
      "name": "pad",
      "on": "moving",
      "mesh": "pad.stl",
      "collision": "hull",
      "friction": 0.9
    }
  ]
}
```

**3. Build it:**

```
.venv/bin/python scripts/build_gripper.py grippers/my_gripper
```

The build does four things:

- finds where the fingertips touch, which becomes gripper 0;
- works out the tool points and makes the collision pieces;
- builds the twin with the new gripper and checks that it doesn't hit its own arm at home;
- builds the station model and measures the jaw gap.

It prints all of these numbers and writes `build/preview.png`, showing the gripper open and closed. **Look at the preview.** A part in the wrong frame shows up there straight away.

**4. Use it:** `SO101_GRIPPER=my_gripper`, or put `my_gripper` in `grippers/active.txt`. Build again after any change to the STLs or to `gripper.json`.

## Fields in `gripper.json`

Each entry in `parts` takes these fields:

| Field         | Default      | Meaning                                                                                                                                                                                                                                                                                                |
| ------------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `on`          | required     | Which body the part is on: `fixed` (the wrist block, with the fixed jaw) or `moving` (on the gripper servo's hinge).                                                                                                                                                                                   |
| `mesh`        | required     | The STL path, relative to the folder. Use `stock:fixed` or `stock:moving` to keep a stock part and add your own parts to it, as the example does.                                                                                                                                                      |
| `frame`       | `stock_mesh` | `stock_mesh`: the STL is in the coordinates of the stock part. `body`: it's already in the body frame.                                                                                                                                                                                                 |
| `pos`, `quat` | none         | A further offset (m) and rotation (w, x, y, z), in that frame.                                                                                                                                                                                                                                         |
| `units`       | `auto`       | `mm`, `m`, or `auto`.                                                                                                                                                                                                                                                                                  |
| `finger`      | `true`       | Whether the part counts as a finger, for where the jaws touch and where the tool point goes. Set `false` for jaw bodies whose fingertips are separate parts.                                                                                                                                           |
| `collision`   | `auto`       | How the twin and the station model see the part's shape:<br>• `auto`: convex pieces covering the part (CoACD if installed, otherwise a slightly larger approximation);<br>• `hull`: a single convex shape, fine for pads;<br>• `none`: no collision;<br>• a list of STL files: your own convex pieces. |
| `hulls`       | 6            | The number of pieces `auto` makes, when CoACD isn't installed.                                                                                                                                                                                                                                         |
| `friction`    | twin default | Contact friction in the twin.                                                                                                                                                                                                                                                                          |
| `rgba`        | dark grey    | The part's colour in the twin.                                                                                                                                                                                                                                                                         |

These fields apply to the whole profile and are all optional:

| Field          | Meaning                                                                                                                                                               |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `closed_rad`   | Overrides the measured angle where the fingers touch, in radians on the stock hinge.                                                                                  |
| `open_rad`     | Overrides the fully open angle. The default is the stock limit.                                                                                                       |
| `tool_point`   | `{"station": [x, y, z], "twin": [x, y, z]}` in m, in the gripper body frame. Overrides the measured tool points.                                                      |
| `mirror_arms`  | For example `["right"]`: an arm whose gripper is built as a mirror image. Its jaws are reflected left-right in the gripper frame, and its servo closes the other way. |
| `rest_opening` | Where the twin leaves an idle gripper (0 is closed, 1 is open), per arm or as `"mirrored"` / `"default"`. Lower it if a wide-open jaw hits the arm at home.           |

## How the tool points are measured

All numbers are in the gripper body frame, with the fingers closed.

- **Station tool point:** midway between the two fingers' inner faces, 4.8 mm back from the finger ends. That's the same set-back as the person-confirmed stock tool point.
- **Twin tool point:** the stock twin's IK point, moved with the fixed finger's inner face and the finger ends. Every grasp was tuned on the stock jaws, and this keeps the same relation to the fingers.

On the Fin-Ray meshes, these rules reproduce the hand-measured values: within 0.3 mm for the station point, exactly for the twin point, and within 0.5° for the closed angle (`tests/test_grippers.py`).

## On the real arms

The station on the robot laptop keeps its own copies of three things: the tool point (`dream_kin.TCP_IN_GRIPPER`), the hulls behind its table check, and which way each gripper servo closes. **The live bridge refuses to start with a gripper the station isn't set up for.** It compares the profile's tool point with `so101_adapter/realrun/station_gripper.json`.

To use a new gripper on the real arms:

1. deploy the new values to the station;
2. calibrate the gripper servos with `station/gripper_calib.py fullcal ... --gripper <name> --closed-rad <rad>`, then put the result in `so101_adapter/realrun/gripper_calibration.json` with `"gripper": "<name>"`. A calibration tagged with another gripper is ignored, and that profile's own range is used instead;
3. update `station_gripper.json`.

Station changes need the owner's OK.

## What is still Fin-Ray-specific

A few tuned numbers in `realrun/live_agent.py` were set with the Fin-Ray jaws on: the table margins and `GRASP_SCAN_HEIGHT_M`. Check them for a very different gripper.

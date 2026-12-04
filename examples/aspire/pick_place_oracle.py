# Reference program for ASPIRE's so101 benchmark (suite "so101", task 0: pick_place). No LLM.
# Written like a generated program: only injected tools and ASPIRE's safe builtins (no imports, no
# RuntimeError). Uses the RGB-only, 5-DoF path:
# look -> localize (carving, no depth) -> top-down 5-DoF grasp -> place.


def check(result, what):
    if not result.ok:
        raise ValueError(f"{what} failed: {result.error}")
    return result


check(so101.look(), "look")
cube = check(localize_object("red cube", camera_name="overhead"), "localize red cube")
disk = check(localize_object("green disk", camera_name="overhead"), "localize green disk")
grasps = check(generate_grasps("overhead", cube.segmentation, backend="so101-top-down"), "grasp generation")
grasp = select_grasp(grasps, strategy="highest_score")
p = grasp.pose.position
q = grasp.pose.quaternion_wxyz
frame = grasp.pose.frame
d = disk.geometry.pose.position
print(f"cube grasp at {[round(v, 3) for v in p]}, disk at {[round(v, 3) for v in d]}")


def at(x, y, z):
    return Pose([x, y, z], q, frame)


def reachable(x, y, z, lowest):
    """A 5-DoF pose over (x, y): fingers straight down if possible, else tilted toward the shoulder
    (a 5-DoF arm reaches further tilted). Tries the grasp's jaw yaw and its 90-degree turns (the cube is
    symmetric), from height z down to `lowest`."""
    yaw = grasp.metadata["jaw_yaw_deg"]
    for height in (z, (z + lowest) / 2, lowest):
        for pitch in (90, 75, 60):
            for turn in (0, 90, -90, 180):
                pose = so101.grasp_pose([x, y, height], yaw_deg=yaw + turn, pitch_deg=pitch)
                if solve_ik(pose).ok:
                    return pose
    raise ValueError(f"no reachable pose over {[x, y]} between z={lowest} and z={z}")


check(open_gripper(), "open")
check(move_to_pose(at(p[0], p[1], p[2] + 0.06)), "above cube")
check(move_to_pose(at(p[0], p[1], p[2])), "descend")
close = close_gripper()
print(f"closed: {close.diagnostics.get('object_between_jaws')}")
check(move_to_pose(reachable(p[0], p[1], p[2] + 0.08, p[2] + 0.04)), "lift")
over = reachable(d[0], d[1], p[2] + 0.08, p[2] + 0.04)
check(move_to_pose(over), "over disk")
lower = Pose([d[0], d[1], p[2] + 0.01], over.quaternion_wxyz, frame)
if not solve_ik(lower).ok:
    lower = reachable(d[0], d[1], p[2] + 0.01, p[2] + 0.01)
check(move_to_pose(lower), "lower")
check(open_gripper(), "release")
check(move_to_pose(over), "retreat")

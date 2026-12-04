# Mock CaP-X program for the live robot API (used by --llm mock; no LLM). Moves the right arm a little and back.
print("state", look()["right"]["commanded_tool_xyz_m"])
print(gripper("right", 1.0))
print(move_tool("right", 0.11, -0.05, 0.10, 90, None))
print(move_tool("right", 0.11, -0.05, 0.06, 90, None))
print(gripper("right", 0.3))
print(home("right"))
print(done(True, "mock program finished"))

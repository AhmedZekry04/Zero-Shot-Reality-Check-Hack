"""Recorder-v2 shard contract shared by the writer and data card."""

WIDTH, HEIGHT = 256, 144
IDLE_CAP, IDLE_RAD = 5, 0.001
PHASES = ("hover", "descend", "close", "lift", "carry", "lower", "insert", "release", "retreat", "settle")
FIELDS = ("imgs", "props", "acts", "eps", "instr", "goals", "goal_eps", "step", "chunk_start", "idle",
          "part_name", "part_id", "part_size_mm", "part_pose", "part_state", "part_clutter", "fixture_pose",
          "goal_target_pose", "goal_part", "active_goal", "phase", "camera")

import io
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from .assets import Surface
from .replay import StateExpert, bc_frame, camera_signature, capture, cli, reset_for_replay, restore
from .scene import build_scene


class RenderOutputTest(unittest.TestCase):
    def test_rejects_unsafe_output_paths_before_rendering(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second, out = (root / name for name in ("first", "second", "out"))
            for directory in (first, second, out):
                directory.mkdir()
            source = first / "episode.npz"
            source.write_bytes(b"rollout")
            alias = root / "alias"
            alias.symlink_to(first, target_is_directory=True)
            target = out / source.name
            target.write_bytes(b"existing BC data")
            for inputs, dest, error in (
                ([source], alias, "must differ from the rollout directory"),
                ([source, second / source.name], root / "unused", "would write the same output"),
                ([source], out, "render output already exists"),
            ):
                with self.subTest(error=error):
                    argv = ["replay", "render", *map(str, inputs), "--out", str(dest), "--assets", str(root)]
                    stderr = io.StringIO()
                    with patch("sys.argv", argv), redirect_stderr(stderr), self.assertRaises(SystemExit) as failure:
                        cli()
                    self.assertEqual(failure.exception.code, 2)
                    self.assertIn(error, stderr.getvalue())
            self.assertEqual(source.read_bytes(), b"rollout")
            self.assertEqual(target.read_bytes(), b"existing BC data")
            self.assertFalse((root / "unused").exists())

    def test_removes_partial_output_when_save_fails(self):
        error = OSError("disk full")

        def fail_after_write(stream, **_batch):
            stream.write(b"partial archive")
            raise error

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, out = root / "episode.npz", root / "out"
            np.savez(source, seed=0)
            argv = ["replay", "render", str(source), "--out", str(out), "--assets", str(root)]
            with (
                patch("sys.argv", argv),
                patch("sim_photoreal.replay.surfaces"),
                patch("sim_photoreal.replay.create_context"),
                patch("sim_photoreal.replay.render_rollout", return_value={"eps": [0]}),
                redirect_stdout(io.StringIO()),
            ):
                with patch("sim_photoreal.replay.np.savez", side_effect=fail_after_write):
                    with self.assertRaises(OSError) as failure:
                        cli()
                self.assertIs(failure.exception, error)
                target = out / source.name
                self.assertFalse(target.exists())
                cli()
                with np.load(target) as result:
                    np.testing.assert_array_equal(result["eps"], [0])


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rollout = StateExpert("bolt_to_tray", 0, 3).record_seed(0)
        cls.env = reset_for_replay(cls.rollout)

    def test_scene_keeps_physics_and_projection(self):
        judged = self.env.model
        photo = build_scene(self.env, {"stainless_steel": Surface((0.27, 0.3, 0.32), 1.0, 0.3)})
        for field in ("body_mass", "body_inertia", "geom_size", "geom_type", "geom_dataid", "geom_pos", "geom_quat",
                      "geom_contype", "geom_conaffinity", "geom_friction", "mesh_vert", "mesh_face", "qpos0"):
            np.testing.assert_array_equal(getattr(judged, field), getattr(photo, field), err_msg=field)
        np.testing.assert_array_equal(camera_signature(judged), camera_signature(photo))
        old, new = mujoco.MjData(judged), mujoco.MjData(photo)
        for state in self.rollout["states"]:
            restore(judged, old, state)
            restore(photo, new, state)
            for field in ("qpos", "xpos", "xquat", "cam_xpos", "cam_xmat"):
                np.testing.assert_array_equal(getattr(old, field), getattr(new, field), err_msg=field)
        for _ in range(50):
            mujoco.mj_step(judged, old)
            mujoco.mj_step(photo, new)
            np.testing.assert_array_equal(capture(judged, old), capture(photo, new))
        self.assertNotEqual(judged.mat_metallic[judged.material("mat_bolt").id],
                            photo.mat_metallic[photo.material("mat_bolt").id])

    def test_bc_frame_order(self):
        images = {name: np.full((360, 640, 3), value, np.uint8)
                  for name, value in (("left", 75), ("wrist", 25), ("right", 128))}
        frame = bc_frame(images)
        self.assertEqual(frame.shape, (54, 96, 9))
        self.assertEqual(frame.dtype, np.uint8)
        np.testing.assert_array_equal(frame[0, 0], [25, 25, 25, 75, 75, 75, 128, 128, 128])

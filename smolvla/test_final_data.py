import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from smolvla.data import FPS, JOINTS, LIVE_KEYS, PACK_REVISION, REPO_ID, SIZE
from smolvla.final_data import MANIFEST, SEMANTICS, sha256, source_uri, validate


class FinalDataTest(unittest.TestCase):
    uri = "team-demos:/approved/v1"
    prompt = "Put the nut in the tray."
    task = {"task_id": "train_nut", "instructions": [prompt],
            "parts": [{"id": "piece", "part": "nut_m24"}],
            "goals": [{"part": "piece", "seat": "tray"}]}
    frames = "data/chunk-000/file-000.parquet"

    @classmethod
    def setUpClass(cls):
        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets import LeRobotDataset

        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.fixture = Path(work.name) / "fixture"
        keys = ("observation.state", "action")
        vector = {"dtype": "float32", "shape": (7,), "names": None}
        video = {"dtype": "video", "shape": (SIZE, SIZE, 3), "names": ["height", "width", "channels"]}
        features = {**dict.fromkeys(keys, vector), **dict.fromkeys(LIVE_KEYS, video)}
        dataset = LeRobotDataset.create(
            REPO_ID, FPS, features, root=cls.fixture, video_backend="pyav",
            streaming_encoding=True, encoder_threads=1,
            rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="ultrafast", crf=18, g=2),
        )
        for _ in range(3):
            dataset.add_frame({"task": cls.prompt, **dict.fromkeys(keys, np.zeros(7, dtype=np.float32)),
                               **dict.fromkeys(LIVE_KEYS, np.zeros((SIZE, SIZE, 3), dtype=np.uint8))})
        dataset.save_episode()
        dataset.finalize()
        info_path = cls.fixture / "meta/info.json"
        info = json.loads(info_path.read_text())
        for name, dtype, length in (("task_id", "string", 1), ("sim_seed", "int64", 1),
                                    ("step", "int64", 1), ("sent", "float32", 7)):
            info["features"][name] = {"dtype": dtype, "shape": [length], "names": None}
        info_path.write_text(json.dumps(info))
        path = cls.fixture / cls.frames
        rows = pq.read_table(path)
        for name, values in {"task_id": ["train_nut"] * 3, "sim_seed": [42000] * 3,
                             "step": [0, 1, 2], "sent": [[0.] * 7] * 3}.items():
            rows = rows.append_column(name, pa.array(values, type=pa.list_(pa.float32(), 7) if name == "sent" else None))
        pq.write_table(rows, path)

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name) / "dataset"
        shutil.copytree(self.fixture, self.root)

    def replace_rows(self, **updates):
        path = self.root / self.frames
        rows = pq.read_table(path)
        for name, values in updates.items():
            index = rows.schema.get_field_index(name)
            rows = rows.set_column(index, name, pa.array(values, type=rows.schema.field(index).type))
        pq.write_table(rows, path)

    def pin(self, semantics=SEMANTICS["delta"], **overrides):
        manifest = {
            "schema_version": 1, "dataset_uri": self.uri, "contestant_pack": PACK_REVISION,
            "action_semantics": semantics, "joint_order": list(JOINTS), "tasks": {"train_nut": self.task},
            "fields": {"task": "task_id", "seed": "sim_seed", "step": "step", "submitted": "sent"},
            "files": {p.relative_to(self.root).as_posix(): sha256(p)
                      for p in sorted(self.root.rglob("*")) if p.is_file() and p.name != MANIFEST},
            **overrides,
        }
        path = self.root / MANIFEST
        path.write_text(json.dumps(manifest))
        return sha256(path)

    def check(self, digest=None, mode="delta", mocks=(), *, tracking_error_input=False):
        return validate(self.root, self.uri, digest or self.pin(), mode, mocks,
                        tracking_error_input=tracking_error_input)

    def test_valid_export_and_pinned_sources(self):
        from lerobot.datasets import LeRobotDataset

        report = self.check()
        self.assertEqual((report["ok"], report["episodes"], report["frames"]), (True, 1, 3))
        dataset = LeRobotDataset(REPO_ID, root=self.root, video_backend="pyav", return_uint8=True,
                                 delta_timestamps={"action": [i / FPS for i in range(16)]})
        sample = dataset[0]
        self.assertEqual(tuple(sample["action"].shape), (16, 7))
        self.assertEqual(tuple(sample[LIVE_KEYS[0]].shape), (3, SIZE, SIZE))
        self.assertEqual(source_uri(self.uri), ("volume", "team-demos", "approved/v1"))
        self.assertEqual(source_uri("hf://team/demos@" + "a" * 40)[0], "hf")
        for invalid in ("hf://team/demos@main", "hf://team/demos", "team-demos:/../v1"):
            with self.subTest(uri=invalid), self.assertRaises(ValueError):
                source_uri(invalid)

    def test_tracking_error_preflight_rejects_missing_feedback_or_target(self):
        with self.assertRaisesRegex(ValueError, "requires feedback-aligned demonstrations"):
            self.check(tracking_error_input=True)
        digest = self.pin(generation={"feedback_prefix": 8})
        with self.assertRaisesRegex(ValueError, "requires float32 six-vector target_before"):
            self.check(digest, tracking_error_input=True)

    def test_unpinned_or_modified_export(self):
        self.pin()
        with self.assertRaisesRegex(ValueError, "manifest hash mismatch"):
            self.check("0" * 64)
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.check(self.pin(contestant_pack="unknown"))
        digest = self.pin()
        self.replace_rows(sim_seed=[42001] * 3)
        with self.assertRaisesRegex(ValueError, "file hash mismatch"):
            self.check(digest)

    def test_wrong_action_semantics(self):
        with self.assertRaisesRegex(ValueError, "semantics"):
            self.check(mode="abs")
        self.replace_rows(action=[[1.0] * 7] * 3)
        with self.assertRaisesRegex(ValueError, "delta exceeds"):
            self.check()
        self.assertEqual(self.check(self.pin(SEMANTICS["abs"]), mode="abs")["action_mode"], "abs")

    def test_submitted_commands_must_match(self):
        self.replace_rows(sent=[[0.01] * 7] * 3)
        with self.assertRaisesRegex(ValueError, "differs from submitted"):
            self.check()

    def test_temporal_gaps_fail(self):
        for field, drift in (("step", [0, 1, 3]), ("frame_index", [0, 1, 3]),
                             ("timestamp", [0., 0.05, 0.15]), ("index", [0, 1, 3])):
            with self.subTest(field=field):
                self.replace_rows(**{field: drift})
                with self.assertRaisesRegex(ValueError, "nonconsecutive"):
                    self.check()
                shutil.copyfile(self.fixture / self.frames, self.root / self.frames)

    def test_benchmark_seed_and_renamed_mock_fail(self):
        mock = {**self.task, "task_id": "mock_nut", "parts": [{"id": "different", "part": "nut_m24"}],
                "goals": [{"part": "different", "seat": "tray"}]}
        with self.assertRaisesRegex(ValueError, "mock benchmark task match"):
            self.check(mocks=[mock])
        self.replace_rows(sim_seed=[9002] * 3)
        with self.assertRaisesRegex(ValueError, "benchmark seed"):
            self.check()
        self.replace_rows(sim_seed=[9102] * 3)
        with self.assertRaisesRegex(ValueError, "benchmark seed"):
            self.check()

    def test_gripper_and_feature_shape_fail(self):
        self.replace_rows(action=[[0.] * 6 + [1.01]] * 3)
        with self.assertRaisesRegex(ValueError, "gripper command"):
            self.check()
        path = self.root / "meta/info.json"
        info = json.loads(path.read_text())
        for key, message in (("observation.state", "seven-vector"), (LIVE_KEYS[0], "camera feature")):
            original = info["features"][key]["shape"]
            info["features"][key]["shape"] = [1]
            path.write_text(json.dumps(info))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, message):
                self.check()
            info["features"][key]["shape"] = original

    def test_camera_locator_must_point_to_a_verified_clip(self):
        path = self.root / "meta/episodes/chunk-000/file-000.parquet"
        rows = pq.read_table(path)
        key = f"videos/{LIVE_KEYS[0]}/file_index"
        pq.write_table(rows.set_column(rows.schema.get_field_index(key), key, pa.array([2])), path)
        with self.assertRaisesRegex(ValueError, "video locator"):
            self.check()

    def test_camera_ranges_must_not_overlap_in_the_same_file(self):
        self.replace_rows(episode_index=[0, 1, 1], frame_index=[0, 0, 1],
                          timestamp=[0., 0., 1 / FPS], step=[0, 0, 1], sim_seed=[42000, 42001, 42001])
        info_path = self.root / "meta/info.json"
        info = json.loads(info_path.read_text())
        info["total_episodes"] = 2
        info_path.write_text(json.dumps(info))
        path = self.root / "meta/episodes/chunk-000/file-000.parquet"
        metadata = pq.read_table(path)
        first = {**metadata.to_pylist()[0], "length": 1, "dataset_to_index": 1}
        second = {**first, "episode_index": 1, "length": 2, "dataset_from_index": 1, "dataset_to_index": 3}
        for key in LIVE_KEYS:
            first[f"videos/{key}/to_timestamp"] = 1 / FPS
            second[f"videos/{key}/from_timestamp"] = 1 / FPS
            second[f"videos/{key}/to_timestamp"] = 3 / FPS
        pq.write_table(pa.Table.from_pylist([first, second], schema=metadata.schema), path)
        self.assertEqual(self.check()["episodes"], 2)

        for key in LIVE_KEYS:
            second[f"videos/{key}/from_timestamp"] = 0.
            second[f"videos/{key}/to_timestamp"] = 2 / FPS
        pq.write_table(pa.Table.from_pylist([first, second], schema=metadata.schema), path)
        with self.assertRaisesRegex(ValueError, "overlapping video ranges"):
            self.check()


if __name__ == "__main__":
    unittest.main()

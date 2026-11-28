"""Offline schema-v3 policy for the seven-dimensional UR12e checkpoint."""

import base64
import hashlib
import io
import json
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from rc_sdk.policy import Policy

from smolvla.data import CAMERAS, LIVE_KEYS, SIZE
from smolvla.safety import HOME_Q, feedback_demo_delta, safe_delta


def format_chunk(actions: torch.Tensor, prefix: int) -> dict:
    if actions.ndim != 2 or actions.shape[1] != 7 or not 1 <= prefix <= min(16, len(actions)):
        raise ValueError("expected a valid (horizon, 7) action chunk and prefix")
    selected = actions[:prefix].to(dtype=torch.float64, device="cpu")
    if not torch.isfinite(selected).all():
        raise ValueError("SmolVLA produced non-finite actions")
    values = selected[:, :6].clamp(-0.05, 0.05).tolist()
    grippers = selected[:, 6].clamp(0, 1).tolist()
    return {"type": "action_chunk", "actions": [
        {"type": "joint_delta", "values": row, "gripper": gripper}
        for row, gripper in zip(values, grippers)
    ]}


def image_tensor(encoded: str, pad: bool = True) -> torch.Tensor:
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as image:
        if image.format != "JPEG" or image.size != (640, 360):
            raise ValueError("expected a 640x360 JPEG")
        rgb = image.convert("RGB")
        if pad:
            rgb = ImageOps.pad(rgb, (SIZE, SIZE), method=Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).contiguous()


def state_with_tracking_error(state: torch.Tensor, target) -> torch.Tensor:
    target = torch.as_tensor(target, dtype=state.dtype, device=state.device)
    return torch.cat((state, target - state[..., :6]), dim=-1)


class UR12eSmolVLA(Policy):
    pad_input = True
    feedback_prefix = 0
    tracking_error_input = False

    def load(self) -> None:
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        root = Path(os.environ.get("RC_WEIGHTS_DIR", "/weights"))
        vlm = root / "vlm"
        if not (vlm / "config.json").is_file() or not (vlm / "tokenizer.json").is_file():
            raise FileNotFoundError(f"missing local VLM files under {vlm}")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        config = PreTrainedConfig.from_pretrained(root, local_files_only=True)
        config.device = self.device
        config.vlm_model_name = str(vlm)
        config.load_vlm_weights = False
        settings = root / "inference.json"
        overrides = json.loads(settings.read_text()) if settings.is_file() else {}
        self.prefix = int(overrides.get("prefix", 8))
        if not 1 <= self.prefix <= min(16, config.chunk_size):
            raise ValueError(f"invalid inference prefix: {self.prefix}")
        self.feedback_prefix = overrides.get("feedback_prefix", 0)
        if self.feedback_prefix not in (0, self.prefix):
            raise ValueError("feedback demonstration and execution prefixes must match")
        self.tracking_error_input = overrides.get("tracking_error_input", False)
        state_shape = config.input_features["observation.state"].shape
        if tuple(state_shape) != ((13,) if self.tracking_error_input else (7,)):
            raise ValueError("state shape does not match tracking error input setting")
        self.policy = SmolVLAPolicy.from_pretrained(root, config=config, strict=True, local_files_only=True)
        if self.device == "cuda":
            self.policy.to(dtype=torch.bfloat16)
        self.preprocess, self.postprocess = make_pre_post_processors(
            config, pretrained_path=root,
            preprocessor_overrides={"device_processor": {"device": self.device},
                                    "tokenizer_processor": {"tokenizer_name": str(vlm)}},
        )
        self.episode = None
        self.memo = None
        self.target = HOME_Q.copy()
        self.pending = []
        input_shape = config.input_features[LIVE_KEYS[0]].shape
        self.pad_input = tuple(input_shape[-2:]) == (SIZE, SIZE)
        zero = torch.zeros(input_shape, dtype=torch.uint8)
        self.predict({"observation.state": torch.zeros(state_shape), "task": "Pick up the bolt.",
                      **dict.fromkeys(LIVE_KEYS, zero)}, "warmup", 0)
        self.policy.reset()

    @torch.inference_mode()
    def predict(self, frame: dict, episode: str, step: int) -> dict:
        seed = int.from_bytes(hashlib.blake2b(f"{episode}:{step}".encode(), digest_size=8).digest(), "little")
        generator = torch.Generator(device=self.device).manual_seed(seed)
        config = self.policy.config
        noise = torch.randn((1, config.chunk_size, config.max_action_dim), generator=generator,
                            device=self.device)
        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if self.device == "cuda" else nullcontext()
        with autocast:
            chunk = self.policy.predict_action_chunk(self.preprocess(frame), noise=noise)
        actions = self.postprocess(chunk.float())
        return self.format_prediction(actions[0])

    def format_prediction(self, actions: torch.Tensor) -> dict:
        return format_chunk(actions, self.prefix)

    def requested_delta(self, reference, values):
        return values

    def act(self, obs: dict) -> dict:
        episode, step = obs["episode_id"], obs["step"]
        if self.memo is not None and self.memo[:2] == (episode, step):
            return self.memo[2]
        proprio = obs["proprio"]
        frame = {
            "observation.state": torch.tensor([*proprio["joint_pos"], proprio["gripper"]], dtype=torch.float32),
            "task": obs["instruction"],
            **{key: image_tensor(obs["images"][view], self.pad_input) for key, view in zip(LIVE_KEYS, CAMERAS)},
        }
        return self.act_from_frame(frame, episode, step, proprio["joint_pos"])

    def act_from_frame(self, frame, episode, step, joint_pos):
        self.sync_target(episode, step)
        if self.tracking_error_input:
            frame = {**frame, "observation.state": state_with_tracking_error(frame["observation.state"], self.target)}
        return self.submit_intents(self.predict(frame, episode, step), episode, step, joint_pos)

    def sync_target(self, episode, step):
        if episode != self.episode or step == 0:
            self.policy.reset()
            self.episode = episode
            self.target = HOME_Q.copy()
            self.pending = []
        elif self.memo is not None:
            applied = min(len(self.pending), max(0, step - self.memo[1]))
            if self.feedback_prefix:
                for delta in self.pending[:applied]:
                    self.target += delta
            elif applied:
                self.target += np.sum(self.pending[:applied], axis=0)
    def submit_intents(self, action, episode, step, joint_pos):
        reference = self.target.copy()
        measured = np.array(joint_pos, dtype=np.float64)
        self.pending = []
        for element in action["actions"]:
            intent = self.requested_delta(reference, element["values"])
            delta = (feedback_demo_delta(reference, intent, measured) if self.feedback_prefix
                     else safe_delta(reference, intent, measured, feedback=True))
            reference += delta
            self.pending.append(delta)
            element["values"] = delta.tolist()
        self.memo = (episode, step, action)
        return action

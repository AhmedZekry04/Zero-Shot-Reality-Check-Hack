"""Schema-v3 Reality Check Policy wrapper for FLUX 3 Action (offline BF16 + compiled flex-fna).

Loads the fine-tuned FLUX 3 Action checkpoint, frozen Video VAE, and frozen Qwen3-VL-4B text
encoder strictly from RC_WEIGHTS_DIR (/weights) with zero network access. Tracks the
commanded joint target from HOME_Q, converts predicted absolute joint targets to clamped
±0.05 rad deltas, and emits schema-v3 action_chunk responses (<=16 actions).
"""
from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any

import numpy as np
from rc_sdk.contract import MAX_JOINT_DELTA
from rc_sdk.policy import Policy

HOME_Q = np.array([-0.2055, -1.1091, 1.6007, -1.9708, -1.5708, 1.5708], dtype=np.float64)
JOINT_LIMITS = np.array([6.28319, 6.28319, 2.792526803190927, 6.28319, 6.28319, 6.28319], dtype=np.float64)
CAMERA_KEYS = (
    ("wrist", "observation.images.wrist"),
    ("left", "observation.images.left"),
    ("right", "observation.images.right"),
)


def _weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def _resolve_layout(root: Path) -> tuple[Path, Path, Path]:
    """Support either flat single-repo layout or subfolder layout under /weights."""
    policy_dir = root / "policy" if (root / "policy" / "config.json").is_file() else root
    vae_candidates = [
        root / "video_vae.safetensors",
        root / "flux-3-action-base" / "video_vae.safetensors",
        policy_dir / "video_vae.safetensors",
    ]
    txt_candidates = [
        root / "text_encoder",
        root / "flux-3-action-base" / "text_encoder",
        policy_dir / "text_encoder",
    ]
    vae_path = next((p for p in vae_candidates if p.is_file()), None)
    txt_path = next((p for p in txt_candidates if p.is_dir()), None)
    if not (policy_dir / "config.json").is_file():
        raise RuntimeError(f"FLUX 3 policy config.json not found under {root}")
    if vae_path is None:
        raise RuntimeError(f"video_vae.safetensors not found under {root}")
    if txt_path is None:
        raise RuntimeError(f"text_encoder directory not found under {root}")
    return policy_dir, vae_path, txt_path


def _enable_compiled_flex_fna() -> None:
    import natten
    from lerobot.policies.flux3.f3 import video_vae as _f3_vvae

    natten.allow_flex_compile(True)
    if getattr(_f3_vvae, "_rc_flex_wrapped", False):
        return
    orig_na2d = _f3_vvae.na2d
    orig_na3d = _f3_vvae.na3d

    def _wrap(fn):
        def _inner(*args, **kwargs):
            kwargs.setdefault("backend", "flex-fna")
            kwargs.setdefault("torch_compile", True)
            return fn(*args, **kwargs)

        return _inner

    _f3_vvae.na2d = _wrap(orig_na2d)
    _f3_vvae.na3d = _wrap(orig_na3d)
    _f3_vvae._rc_flex_wrapped = True


def _decode_b64_rgb(b64_str: str) -> np.ndarray:
    from PIL import Image

    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    arr = np.asarray(img, dtype=np.uint8)
    if arr.shape[:2] != (360, 640):
        img = img.resize((640, 360), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.uint8)
    return arr


class Flux3ActionPolicy(Policy):
    def __init__(self) -> None:
        self.policy = None
        self.preprocess = None
        self.postprocess = None
        self._history_step = None
        self._episode_id: str | None = None
        self._q_tgt: np.ndarray = HOME_Q.copy()
        self.exec_steps: int = max(1, min(16, int(os.environ.get("FLUX3_EXEC_STEPS", "12"))))

    def load(self) -> None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["F3_NATTEN_BACKEND"] = "flex-fna"

        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.flux3.modeling_flux3 import Flux3Policy
        from lerobot.policies.flux3.processor_flux3 import ObservationHistoryNormalizerProcessorStep

        _enable_compiled_flex_fna()

        root = _weights_dir()
        policy_dir, vae_path, txt_path = _resolve_layout(root)

        config = PreTrainedConfig.from_pretrained(str(policy_dir), local_files_only=True)
        config.video_vae_id = str(vae_path)
        config.text_encoder_id = str(txt_path)
        config.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.policy = Flux3Policy.from_pretrained(str(policy_dir), config=config, local_files_only=True)
        self.policy.to(config.device)
        self.policy.eval()
        if "FLUX3_EXEC_STEPS" not in os.environ:
            exec_steps_file = root / "flux3_exec_steps.txt"
            if exec_steps_file.exists():
                self.exec_steps = max(1, min(16, int(exec_steps_file.read_text().strip())))
            else:
                self.exec_steps = 8 if int(self.policy.config.num_inference_steps) <= 1 else 12

        # Guard single-frame VAE encoding against 45-frame padding if a frame-conditioned checkpoint is loaded.
        vae = self.policy.frozen.video_vae
        orig_encode = vae.encode

        def _fast_encode(video):
            if video.shape[2] == 1:
                return vae.encode_task(video)
            return orig_encode(video)

        vae.encode = _fast_encode

        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            pretrained_path=str(policy_dir),
            preprocessor_overrides={"device_processor": {"device": config.device}},
        )
        self._history_step = next(
            (s for s in self.preprocess.steps if isinstance(s, ObservationHistoryNormalizerProcessorStep)),
            None,
        )

        # Warmup once during load() so Triton FlexAttention kernels compile before /act timing starts.
        if torch.cuda.is_available():
            dummy = {
                cam_key: torch.zeros((1, 3, 360, 640), dtype=torch.uint8)
                for _, cam_key in CAMERA_KEYS
            }
            dummy["observation.state"] = torch.zeros((1, 7), dtype=torch.float32)
            dummy["task"] = "Place the fastener onto the target."
            self._reset_episode(HOME_Q)
            with torch.inference_mode():
                b = self.preprocess(dummy)
                c = self.policy.predict_action_chunk(b)
                _ = self.postprocess(c)
            torch.cuda.synchronize()
            self._episode_id = None

        print(
            f"[flux3] loaded {policy_dir} (steps={self.policy.config.num_inference_steps}, "
            f"exec_steps={self.exec_steps}, device={config.device})",
            flush=True,
        )

    def _reset_episode(self, q_init: np.ndarray) -> None:
        self._q_tgt = np.asarray(q_init, dtype=np.float64).copy()
        self.policy.reset()
        self.preprocess.reset()
        self.postprocess.reset()

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        import torch

        ep_id = str(obs.get("episode_id", ""))
        step = int(obs.get("step", 0))
        proprio = obs["proprio"]
        joint_pos = np.asarray(proprio["joint_pos"], dtype=np.float32)
        gripper = float(proprio["gripper"])
        if ep_id != self._episode_id or step == 0:
            self._episode_id = ep_id
            self._reset_episode(joint_pos)

        state = np.concatenate([joint_pos, [gripper]]).astype(np.float32)

        images = obs["images"]
        raw_obs: dict[str, Any] = {
            "observation.state": torch.from_numpy(state).unsqueeze(0),
            "task": str(obs.get("instruction", "")),
        }
        for obs_name, cam_key in CAMERA_KEYS:
            arr = _decode_b64_rgb(images[obs_name])
            raw_obs[cam_key] = torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous().unsqueeze(0)

        # Anchor delta integration on the tracked commanded target (not measured joint_pos).
        if self._history_step is not None:
            cmd_anchor = np.concatenate([self._q_tgt.astype(np.float32), [gripper]]).astype(np.float32)
            self._history_step.last_command = torch.from_numpy(cmd_anchor).unsqueeze(0)

        with torch.inference_mode():
            batch = self.preprocess(raw_obs)
            chunk = self.policy.predict_action_chunk(batch)
            abs_targets = self.postprocess(chunk)

        preds = abs_targets[0].detach().float().cpu().numpy()  # (chunk_size, 7)
        k = min(self.exec_steps, preds.shape[0], 16)
        actions = []
        for i in range(k):
            target_q = np.clip(preds[i, :6].astype(np.float64), -JOINT_LIMITS, JOINT_LIMITS)
            dq = np.clip(target_q - self._q_tgt, -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
            self._q_tgt = np.clip(self._q_tgt + dq, -JOINT_LIMITS, JOINT_LIMITS)
            grip = float(np.clip(preds[i, 6], 0.0, 1.0))
            actions.append(
                {
                    "type": "joint_delta",
                    "values": [float(v) for v in dq],
                    "gripper": grip,
                }
            )
        return {"type": "action_chunk", "actions": actions}

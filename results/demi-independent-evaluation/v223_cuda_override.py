"""Evaluation entry point. Change only ScenePerception's requested device."""

import hashlib
import json
import os
from pathlib import Path

import torch

from policy import assembly, perc_net

_scene_perception = assembly.ScenePerception


def cuda_scene_perception(*args, **kwargs):
    kwargs["device"] = "cuda"
    return _scene_perception(*args, **kwargs)


assembly.ScenePerception = cuda_scene_perception


def describe_model(model, precision_state=None):
    if model is None:
        return None
    parameter = next(model.parameters())
    return {
        "device": str(parameter.device),
        "parameter_dtype": str(parameter.dtype),
        "fp32_fallback": precision_state,
    }


class Policy(assembly.Policy):
    def load(self):
        actual = hashlib.sha256(Path(assembly.__file__).read_bytes()).hexdigest()
        if actual != os.environ["DEMI_V223_ASSEMBLY_SHA256"]:
            raise RuntimeError("The policy process loaded an unexpected assembly.py")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable in the actual policy process")
        super().load()
        stand = os.environ.get("ZS_STAND_SLOW") == "1"
        settle = int(os.environ.get("ZS_PERC_HELD_SETTLE", "3"))
        if (assembly.STAND_SLOW != stand or assembly.HELD_SETTLE != settle
                or not assembly.CONTACT_SLOW or not assembly.SEGMENT_STRAIGHTEN):
            raise RuntimeError("Effective v22.3 flags do not match the assigned arm")
        self._runtime = None
        self._record_runtime()
        print("DEMI_V223_CONFIG " + json.dumps({
            "source": str(Path(assembly.__file__).resolve()),
            "assembly_py_sha256": actual,
            "stand_slow": assembly.STAND_SLOW,
            "contact_slow": assembly.CONTACT_SLOW,
            "segmented_m16_straightening": assembly.SEGMENT_STRAIGHTEN,
            "held_settle_steps": assembly.HELD_SETTLE,
            "j45_settle_steps": assembly.J45_SETTLE,
            "normal_initial_bore_pause_steps": assembly.HELD_SETTLE + (
                assembly.J45_SETTLE if assembly.J45_STEP > assembly.JOINT_STEP else 0
            ),
            "post_straightening_pause_steps": assembly.HELD_SETTLE,
            "gpu_name": torch.cuda.get_device_name(),
            "cuda_capability": list(torch.cuda.get_device_capability()),
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        }), flush=True)

    def _record_runtime(self):
        detector = self.planner.perception.detector.model
        state = {"scene_pose": describe_model(detector)}
        for name, record in (
            ("inventory", perc_net._MODEL),
            ("held_bolt", perc_net._HELD),
            ("held_v2", perc_net._HELD2),
        ):
            state[name] = describe_model(record["net"], record.get("fp32"))
        if any(model is None or not model["device"].startswith("cuda") for model in state.values()):
            raise RuntimeError(f"Expected all v22.3 models on CUDA, got {state}")
        if state != self._runtime:
            print("DEMI_V223_DEVICES " + json.dumps(state), flush=True)
            self._runtime = state

    def act(self, obs):
        result = super().act(obs)
        self._record_runtime()
        return result

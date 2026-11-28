"""Experimental absolute joint-position SmolVLA adapter."""

import numpy as np

from smolvla.policy import UR12eSmolVLA


def absolute_request(reference, prediction):
    return np.clip(np.asarray(prediction, dtype=np.float64) - reference, -0.05, 0.05)


class AbsoluteUR12eSmolVLA(UR12eSmolVLA):
    def format_prediction(self, actions):
        if actions.ndim != 2 or actions.shape[1] != 7 or not 1 <= self.prefix <= min(16, len(actions)):
            raise ValueError("expected a valid (horizon, 7) absolute action chunk and prefix")
        values = actions[:self.prefix].tolist()
        if not np.isfinite(values).all():
            raise ValueError("SmolVLA produced non-finite absolute actions")
        return {"type": "action_chunk", "actions": [
            {"type": "joint_delta", "values": row[:6], "gripper": float(np.clip(row[6], 0, 1))}
            for row in values
        ]}

    def requested_delta(self, reference, values):
        return absolute_request(reference, values)

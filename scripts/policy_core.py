"""Offline reference for the hybrid action adapter. No robot interfaces or collision checks."""
from collections import deque

import numpy as np

JOINTS = np.r_[0:7, 8:15]


def prefetch_lead_s(rtt_ms):
    """Lead time before the next planned splice, estimated from recent round trips."""
    recent = np.asarray(rtt_ms, dtype=float)[-5:]
    if recent.ndim != 1 or not np.isfinite(recent).all() or np.any(recent < 0):
        raise ValueError("Expected non-negative round-trip times in milliseconds")
    return float(recent.mean()) / 1000 + .025 if recent.size else .150


def prepare(current, prediction, limits, previous=None, execute=6, fade=3, max_delta=.08):
    """Use decoded absolute commands. Return paths [execute+1, 2, 7] and the blended chunk.

    State and prediction order: L1..7, left gripper, R1..7, right gripper.
    Limits are supplied by the caller in [2,7,2] order. No hardware constants are included.
    """
    state = np.asarray(current, dtype=float)
    out = np.array(prediction, dtype=float, copy=True)
    bounds = np.asarray(limits, dtype=float)
    if state.shape != (16,) or out.ndim != 2 or out.shape[1] != 16 or not len(out):
        raise ValueError("Expected state [16] and a non-empty prediction [T,16]")
    if bounds.shape != (2, 7, 2) or np.any(bounds[..., 0] > bounds[..., 1]):
        raise ValueError("Invalid joint limits")
    if not all(np.isfinite(x).all() for x in (state, out, bounds, max_delta)):
        raise ValueError("Non-finite input")
    if execute <= 0 or fade < 0 or max_delta <= 0:
        raise ValueError("Invalid execution settings")
    n = min(execute, len(out))
    if previous is not None:
        old = np.asarray(previous, dtype=float)
        if old.ndim != 2 or old.shape[1] != 16 or not np.isfinite(old).all():
            raise ValueError("Invalid previous prediction")
        overlap = min(fade, n, max(0, len(old)-execute))
        if overlap:
            alpha = np.linspace(0, 1, overlap+2)[1:-1, None]
            tail = old[execute:execute+overlap, JOINTS]
            out[:overlap, JOINTS] = tail + alpha * (out[:overlap, JOINTS]-tail)
    goals = np.clip(out[:n, JOINTS].reshape(n, 2, 7), bounds[..., 0], bounds[..., 1])
    path = [state[JOINTS].reshape(2, 7)]
    for goal in goals:
        step = goal - path[-1]
        # Scale each arm as a vector so the largest joint increment respects the cap.
        scale = np.maximum(1., np.max(np.abs(step), axis=1, keepdims=True)/max_delta)
        path.append(path[-1] + step/scale)
    return np.stack(path), out


class PourStall:
    """Offline replay of the one-shot trigger. A sample is a guard call, not a video frame."""

    def __init__(self):
        self.window = deque(maxlen=6)
        self.used = False

    def observe(self, q, both_closed, tilt_deg):
        q = np.asarray(q, dtype=float)
        if q.shape != (14,) or not np.isfinite(q).all() or not np.isfinite(tilt_deg):
            raise ValueError("Expected 14 finite joint angles and a finite tilt")
        if self.used or not both_closed or tilt_deg < 80:
            self.window.clear()
            return False
        self.window.append(q.copy())
        if len(self.window) == self.window.maxlen and np.ptp(self.window, axis=0).max() < .055:
            self.used = True
            return True
        return False

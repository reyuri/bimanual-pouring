"""Offline, hardware-independent extracts of the geometric and blending logic."""
from math import cos, pi
import numpy as np


def cup_xy(points, camera_xy, table_z, radius=.038):
    """Input: one side of a workspace cloud in base coordinates (metres)."""
    p = np.asarray(points, dtype=float)
    z = p[:, 2] - table_z
    p = p[(z >= .025) & (z <= .165)]
    if len(p) < 75:
        raise ValueError("Insufficient depth support")
    med = np.median(p[:, :2], axis=0)
    p = p[np.linalg.norm(p[:, :2] - med, axis=1) <= .065]
    if len(p) < 60:
        raise ValueError("Sparse cup cluster")
    z = p[:, 2] - table_z
    h = np.quantile(z, .96)
    band = p[(z >= max(.035, h - .065)) & (z <= h - .010)]
    xy = (band if len(band) >= 40 else p)[:, :2]
    m = np.median(xy, axis=0)
    ray = m - np.asarray(camera_xy)
    if np.linalg.norm(ray) < 1e-6:
        raise ValueError("Degenerate viewing direction")
    ray /= np.linalg.norm(ray)
    return m + ray * (np.quantile((xy - m) @ ray, .10) + radius)


def splice(old, new, elapsed, duration=.120):
    """Cross-fade corresponding samples from two already planned trajectories."""
    if duration <= 0 or not np.isfinite([elapsed, duration]).all():
        raise ValueError("Invalid blend time")
    u = np.clip(elapsed / duration, 0., 1.)
    weight = .5 * (1. - cos(pi * u))
    return (1. - weight) * np.asarray(old) + weight * np.asarray(new)


class PocketGuard:
    """Latch on two consecutive valid depth hits from distinct, ordered frames."""

    def __init__(self, threshold):
        self.threshold = threshold
        self.last_frame = None
        self.hits = 0

    def update(self, frame_id, median_depth_m):
        if self.hits >= 2:
            return True
        if frame_id != self.last_frame:
            self.last_frame = frame_id
            valid = median_depth_m is not None and .045 < median_depth_m <= self.threshold
            self.hits = self.hits + 1 if valid else 0
        return self.hits >= 2

if __name__ == "__main__":
    # Synthetic front wall at x=.462 m. Expected centre x=.500 m.
    cloud = np.column_stack([np.full(100, .462), np.linspace(-.02, .02, 100),
                             np.linspace(.03, .14, 100)])
    np.testing.assert_allclose(cup_xy(cloud, [0., 0.], 0.)[0], .500, atol=.001)
    a, b = np.zeros(14), np.ones(14)
    for t, expected in [(0, a), (.06, .5*b), (.12, b)]:
        np.testing.assert_allclose(splice(a, b, t), expected)
    print("Synthetic geometry and 14-axis blending checks passed.")

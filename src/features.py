"""Feature engineering for static postures and dynamic fingertip motion.

Static input: 42 values = 21 MediaPipe hand landmarks x (x, y), already
wrist-centred and scale-normalised in the release (wrist at the origin,
coordinates in [-1, 1]).
Dynamic input: 32 values = 16 (x, y) fingertip positions over time,
relative to the first position.
"""
import numpy as np

FINGERTIPS = [4, 8, 12, 16, 20]
# MediaPipe hand connections, for plotting skeletons
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7),
               (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13),
               (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
               (18, 19), (19, 20), (0, 17)]
# Joint triples (a, b, c): the angle at b, two per finger
JOINTS = [(1, 2, 3), (2, 3, 4), (5, 6, 7), (6, 7, 8), (9, 10, 11),
          (10, 11, 12), (13, 14, 15), (14, 15, 16), (17, 18, 19),
          (18, 19, 20)]


def static_features(X: np.ndarray) -> np.ndarray:
    """42 raw coords + 10 fingertip-pair distances + 10 joint angles = 62."""
    lm = X.reshape(len(X), 21, 2).astype(float)
    pairs = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    dists = np.stack(
        [np.linalg.norm(lm[:, FINGERTIPS[i]] - lm[:, FINGERTIPS[j]], axis=1)
         for i, j in pairs], axis=1)
    angles = []
    for a, b, c in JOINTS:
        v1, v2 = lm[:, a] - lm[:, b], lm[:, c] - lm[:, b]
        cos = (np.sum(v1 * v2, axis=1)
               / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-9))
        angles.append(np.arccos(np.clip(cos, -1, 1)))
    return np.hstack([X, dists, np.stack(angles, axis=1)])


def dynamic_features(X: np.ndarray) -> np.ndarray:
    """32 raw positions + 30 step vectors + 9 trajectory summaries = 71.

    The summaries (net displacement, path length, speed, bounding box)
    describe the motion in a way that does not depend on exactly which
    frame the movement happened in.
    """
    traj = X.reshape(len(X), 16, 2).astype(float)
    steps = np.diff(traj, axis=1)                      # (n, 15, 2)
    speed = np.linalg.norm(steps, axis=2)              # (n, 15)
    net = traj[:, -1] - traj[:, 0]                     # net displacement
    net_len = np.linalg.norm(net, axis=1)
    summary = np.column_stack([
        net,                                           # dx, dy
        net_len,
        speed.sum(axis=1),                             # total path length
        speed.mean(axis=1), speed.max(axis=1), speed.std(axis=1),
        traj[:, :, 0].max(axis=1) - traj[:, :, 0].min(axis=1),   # width
        traj[:, :, 1].max(axis=1) - traj[:, :, 1].min(axis=1),   # height
    ])
    return np.hstack([X, steps.reshape(len(X), -1), summary])


FEATURISERS = {"static": static_features, "dynamic": dynamic_features}

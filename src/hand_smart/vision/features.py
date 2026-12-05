"""89-dim geometric hand feature extractor, GestureMLP architecture, and keypoint regularizer."""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn

ANGLE_TRIPLETS = [
    (0, 1, 2), (1, 2, 3), (2, 3, 4),
    (0, 5, 6), (5, 6, 7), (6, 7, 8),
    (0, 9, 10), (9, 10, 11), (10, 11, 12),
    (0, 13, 14), (13, 14, 15), (14, 15, 16),
    (0, 17, 18), (17, 18, 19), (18, 19, 20),
]

TIPS = [4, 8, 12, 16, 20]
PIPS = [2, 6, 10, 14, 18]
MCPS = [1, 5, 9, 13, 17]
CHAINS = [
    (1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
]

# Reverse permutation for Ultralytics hand-keypoints flip_idx bug
BUGGY_FLIP_PERM = [0, 1, 2, 4, 3, 10, 11, 12, 13, 14, 5, 6, 7, 8, 9, 15, 16, 17, 18, 19, 20]


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(math.hypot(float(a[0] - b[0]), float(a[1] - b[1])))


def _calc_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba_x, ba_y = float(a[0] - b[0]), float(a[1] - b[1])
    bc_x, bc_y = float(c[0] - b[0]), float(c[1] - b[1])
    mag = math.hypot(ba_x, ba_y) * math.hypot(bc_x, bc_y)
    if mag < 1e-6:
        return 180.0
    cos_a = max(-1.0, min(1.0, (ba_x * bc_x + ba_y * bc_y) / mag))
    return math.degrees(math.acos(cos_a))


def skeleton_anatomical_cost(pts: np.ndarray) -> float:
    """Compute anatomical plausibility cost for 21 hand keypoints (lower is cleaner)."""
    pts = np.asarray(pts, dtype=np.float32)
    palm_scale = max(_dist(pts[0], pts[9]), _dist(pts[5], pts[17]), 20.0)
    cost = 0.0

    for chain in CHAINS:
        for a, b in zip(chain[:-1], chain[1:]):
            cost += _dist(pts[a], pts[b]) / palm_scale

    for a, b in [(1, 5), (5, 9), (9, 13), (13, 17)]:
        cost += 1.6 * (_dist(pts[a], pts[b]) / palm_scale)

    wrist = pts[0]
    v5, v9, v13, v17 = pts[5] - wrist, pts[9] - wrist, pts[13] - wrist, pts[17] - wrist
    cross1 = float(v5[0] * v9[1] - v5[1] * v9[0])
    cross2 = float(v9[0] * v13[1] - v9[1] * v13[0])
    cross3 = float(v13[0] * v17[1] - v13[1] * v17[0])
    if not (
        (cross1 >= -15 and cross2 >= -15 and cross3 >= -15)
        or (cross1 <= 15 and cross2 <= 15 and cross3 <= 15)
    ):
        cost += 2.5

    if _dist(pts[3], pts[2]) > _dist(pts[4], pts[2]) * 1.15 and _calc_angle(pts[2], pts[3], pts[4]) < 90.0:
        cost += 1.5
    return cost


def resolve_keypoints(raw_pts: np.ndarray, raw_confs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fix Ultralytics flip permutation if needed and clamp implausible occluded bones."""
    pts = np.asarray(raw_pts, dtype=np.float32).copy()
    confs = np.asarray(raw_confs, dtype=np.float32).copy()

    pts_unflip = pts[BUGGY_FLIP_PERM]
    if skeleton_anatomical_cost(pts_unflip) + 0.15 < skeleton_anatomical_cost(pts):
        pts = pts_unflip.copy()
        confs = confs[BUGGY_FLIP_PERM].copy()

    palm_len = max(_dist(pts[0], pts[9]), _dist(pts[0], pts[5]), 30.0)
    max_bone = palm_len * 0.65

    for mcp, pip, dip, tip in CHAINS:
        if np.linalg.norm(pts[mcp]) < 2.0:
            pts[mcp] = pts[0].copy()
            confs[mcp] = 0.1

        prev_idx = mcp
        prev_dir = pts[mcp] - pts[0]
        norm_dir = float(np.linalg.norm(prev_dir))
        prev_dir = prev_dir / norm_dir if norm_dir > 1e-4 else np.array([0.0, -1.0], dtype=np.float32)

        for idx in (pip, dip, tip):
            bone_vec = pts[idx] - pts[prev_idx]
            bone_len = float(np.linalg.norm(bone_vec))
            if np.linalg.norm(pts[idx]) < 2.0 or bone_len > max_bone * 1.35 or confs[idx] < 0.08:
                step = min(bone_len, max_bone * 0.45) if bone_len > 1e-3 else palm_len * 0.22
                if bone_len > 1e-3 and bone_len > max_bone * 1.35:
                    pts[idx] = pts[prev_idx] + (bone_vec / bone_len) * (max_bone * 0.6)
                else:
                    pts[idx] = pts[prev_idx] + prev_dir * step
                confs[idx] = max(float(confs[idx]), 0.2)
            elif bone_len > 1e-3:
                prev_dir = bone_vec / bone_len
            prev_idx = idx

    return pts, confs


def extract_features_batch(landmarks_np: np.ndarray) -> np.ndarray:
    """
    Extract 89 position- and scale-invariant geometric features from (N, 21, 2) landmarks.
    Matches the exact training feature definition in hagrid_gesture_mlp.pt.
    """
    pts = np.asarray(landmarks_np, dtype=np.float32)
    if pts.ndim != 3 or pts.shape[1:] != (21, 2):
        raise ValueError(f"Expected landmarks shape (N, 21, 2), got {pts.shape}")

    wrist = pts[:, 0:1, :]
    rel = pts - wrist

    d0_9 = np.linalg.norm(pts[:, 9, :] - pts[:, 0, :], axis=-1, keepdims=True)
    d5_17 = np.linalg.norm(pts[:, 17, :] - pts[:, 5, :], axis=-1, keepdims=True)
    max_span = np.max(np.linalg.norm(rel, axis=-1), axis=-1, keepdims=True) * 0.5
    scale = np.maximum(np.maximum(d0_9, d5_17), np.maximum(max_span, 1e-4))

    norm_pts = rel / scale[:, :, None]
    feat_coords = norm_pts.reshape(-1, 42)

    angles_list = []
    for a, b, c in ANGLE_TRIPLETS:
        v1 = pts[:, a, :] - pts[:, b, :]
        v2 = pts[:, c, :] - pts[:, b, :]
        n1 = np.linalg.norm(v1, axis=-1)
        n2 = np.linalg.norm(v2, axis=-1)
        denom = np.maximum(n1 * n2, 1e-6)
        cos_a = np.clip(np.sum(v1 * v2, axis=-1) / denom, -1.0, 1.0)
        ang = np.arccos(cos_a) / math.pi
        angles_list.append(ang[:, None])
    feat_angles = np.concatenate(angles_list, axis=1)

    palm_center = np.mean(norm_pts[:, [0, 5, 9, 13, 17], :], axis=1, keepdims=True)
    dist_tips_wrist = np.linalg.norm(norm_pts[:, TIPS, :], axis=-1)
    dist_tips_palm = np.linalg.norm(norm_pts[:, TIPS, :] - palm_center, axis=-1)
    dist_pips_palm = np.linalg.norm(norm_pts[:, PIPS, :] - palm_center, axis=-1)
    feat_radial = np.concatenate([dist_tips_wrist, dist_tips_palm, dist_pips_palm], axis=1)

    pair_dists = []
    for i in range(len(TIPS)):
        for j in range(i + 1, len(TIPS)):
            d_ij = np.linalg.norm(
                norm_pts[:, TIPS[i], :] - norm_pts[:, TIPS[j], :],
                axis=-1,
                keepdims=True,
            )
            pair_dists.append(d_ij)
    feat_pairs = np.concatenate(pair_dists, axis=1)

    straight_list = []
    for m, p, d, t in CHAINS:
        b1 = np.linalg.norm(norm_pts[:, p, :] - norm_pts[:, m, :], axis=-1)
        b2 = np.linalg.norm(norm_pts[:, d, :] - norm_pts[:, p, :], axis=-1)
        b3 = np.linalg.norm(norm_pts[:, t, :] - norm_pts[:, d, :], axis=-1)
        direct = np.linalg.norm(norm_pts[:, t, :] - norm_pts[:, m, :], axis=-1)
        ratio = direct / np.maximum(b1 + b2 + b3, 1e-5)
        straight_list.append(ratio[:, None])
    feat_straight = np.concatenate(straight_list, axis=1)

    v_axis = pts[:, 9, :] - pts[:, 0, :]
    v_axis_norm = v_axis / np.maximum(np.linalg.norm(v_axis, axis=-1, keepdims=True), 1e-5)

    features = np.concatenate(
        [feat_coords, feat_angles, feat_radial, feat_pairs, feat_straight, v_axis_norm],
        axis=1,
    ).astype(np.float32)
    return features


def extract_features_single(landmarks_21x2: np.ndarray) -> np.ndarray:
    """Extract 89-dim feature vector for a single (21, 2) hand landmark array."""
    pts = np.asarray(landmarks_21x2, dtype=np.float32).reshape(1, 21, 2)
    return extract_features_batch(pts)[0]


class GestureMLP(nn.Module):
    """3-layer MLP matching hagrid_gesture_mlp.pt checkpoint state_dict."""

    def __init__(self, in_features: int = 89, num_classes: int = 19) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

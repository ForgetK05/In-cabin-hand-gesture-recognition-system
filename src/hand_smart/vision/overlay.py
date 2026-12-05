"""OpenCV frame overlay renderer for hand boxes, labels, and 21-point skeletons."""

from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from .types import HandDetection

_HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


def draw_detections_overlay(
    frame: np.ndarray,
    detections: list[HandDetection],
    primary_index: int | None,
    action_resolver: Callable[[str], str],
) -> np.ndarray:
    """Draw bounding boxes, resolved action labels, and 21 keypoints onto frame."""
    fh, fw = frame.shape[:2]
    for idx, det in enumerate(detections):
        x1, y1, x2, y2 = det.bbox
        action = action_resolver(det.gesture_name)
        is_primary = (primary_index == idx)

        if action != "NO_ACTION":
            color = (70, 230, 120) if is_primary else (70, 175, 110)
            label = f"{det.gesture_name} -> {action} ({det.confidence:.2f})"
        elif det.gesture_name == "no_gesture":
            color = (165, 170, 180)
            label = f"no_gesture ({det.confidence:.2f})"
        else:
            color = (0, 205, 235)
            label = f"{det.gesture_name} ({det.confidence:.2f})"

        thickness = 2 if is_primary else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

        if det.keypoints and len(det.keypoints) == 21:
            for a, b in _HAND_CONNECTIONS:
                pa, pb = det.keypoints[a], det.keypoints[b]
                if pa[2] > 0.15 and pb[2] > 0.15:
                    cv2.line(
                        frame,
                        (int(round(pa[0])), int(round(pa[1]))),
                        (int(round(pb[0])), int(round(pb[1]))),
                        (210, 210, 210),
                        1,
                        cv2.LINE_AA,
                    )
            for kp_idx, (kx, ky, kc) in enumerate(det.keypoints):
                if kc > 0.15:
                    pt_col = (0, 190, 255) if kp_idx in (4, 8, 12, 16, 20) else (80, 240, 150)
                    cv2.circle(frame, (int(round(kx)), int(round(ky))), 3, pt_col, -1, cv2.LINE_AA)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        tx = min(max(0, x1), max(0, fw - tw - 10))
        ty = max(y1 - 8, th + 10)
        cv2.rectangle(frame, (tx, ty - th - 6), (tx + tw + 8, ty + 4), (15, 18, 24), -1)
        cv2.putText(frame, label, (tx + 4, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)

    return frame

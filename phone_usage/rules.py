"""Decide whether a detected phone is being used, from body keypoints.

Keypoints follow the 17-point COCO order used by YOLO pose models.
Distances are scaled by the size of the person, so the same rule works for
someone close to the camera and someone far away, at any video resolution.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NOSE, LEFT_EAR, RIGHT_EAR, LEFT_WRIST, RIGHT_WRIST = 0, 3, 4, 9, 10
FACE = (NOSE, LEFT_EAR, RIGHT_EAR)
WRISTS = (LEFT_WRIST, RIGHT_WRIST)


@dataclass(frozen=True)
class Person:
    box: np.ndarray         # (x1, y1, x2, y2)
    keypoints: np.ndarray   # (17, 3): x, y, confidence

    @property
    def size(self) -> float:
        x1, y1, x2, y2 = self.box
        return float(max(x2 - x1, y2 - y1))


@dataclass(frozen=True)
class Rules:
    hand_ratio: float = 0.15            # phone-to-wrist distance / person size
    face_ratio: float = 0.20            # phone-to-face distance / person size
    min_keypoint_confidence: float = 0.35


def center(box) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=float)


def is_phone_in_use(phone_box, people: list[Person], rules: Rules = Rules()) -> bool:
    """True if the phone is close to the wrist or face of any person."""
    phone = center(phone_box)
    for person in people:
        for points, ratio in ((WRISTS, rules.hand_ratio), (FACE, rules.face_ratio)):
            for x, y, confidence in person.keypoints[list(points)]:
                if confidence < rules.min_keypoint_confidence:
                    continue
                if np.hypot(phone[0] - x, phone[1] - y) <= ratio * person.size:
                    return True
    return False

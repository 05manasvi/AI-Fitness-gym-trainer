"""Shared landmark math, smoothing, visibility checks, and base exercise class."""

import math
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import numpy as np

# Standard MediaPipe Pose landmark indices
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

FORM_DISCLAIMER = (
    "Form feedback is approximate landmark-based guidance, not medical or professional assessment."
)


def calculate_angle(a: Dict, b: Dict, c: Dict) -> float:
    """Calculate the interior angle (0-180 degrees) at vertex b formed by points a-b-c."""
    pa = np.array([a["x"], a["y"]], dtype=np.float64)
    pb = np.array([b["x"], b["y"]], dtype=np.float64)
    pc = np.array([c["x"], c["y"]], dtype=np.float64)

    ba = pa - pb
    bc = pc - pb

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0

    cosine = np.dot(ba, bc) / (norm_ba * norm_bc)
    cosine = float(np.clip(cosine, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def calculate_angle_with_vertical(top: Dict, bottom: Dict) -> float:
    """Calculate angle (0-180 degrees) of segment (bottom -> top) relative to straight up."""
    vec = np.array([top["x"] - bottom["x"], top["y"] - bottom["y"]], dtype=np.float64)
    norm = np.linalg.norm(vec)
    if norm < 1e-6:
        return 0.0
    vertical_up = np.array([0.0, -1.0], dtype=np.float64)
    cosine = float(np.clip(np.dot(vec, vertical_up) / norm, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def midpoint(a: Dict, b: Dict) -> Dict:
    """Return the midpoint of two landmarks."""
    return {
        "x": (a["x"] + b["x"]) / 2.0,
        "y": (a["y"] + b["y"]) / 2.0,
        "z": (a.get("z", 0.0) + b.get("z", 0.0)) / 2.0,
        "visibility": min(a.get("visibility", 0.0), b.get("visibility", 0.0)),
    }


def distance_2d(a: Dict, b: Dict) -> float:
    """Return 2D Euclidean distance between two normalized landmarks."""
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def is_visible(landmarks: List[Dict], index: int, min_visibility: float) -> bool:
    """Return True if a landmark index exists and meets minimum visibility."""
    if not landmarks or index < 0 or index >= len(landmarks):
        return False
    return float(landmarks[index].get("visibility", 0.0)) >= min_visibility


def all_visible(landmarks: List[Dict], indices: Tuple[int, ...], min_visibility: float) -> bool:
    """Return True if every requested landmark index meets minimum visibility."""
    return all(is_visible(landmarks, i, min_visibility) for i in indices)


def average_visibility(landmarks: List[Dict], indices: Tuple[int, ...]) -> float:
    """Compute mean visibility over the given landmark indices."""
    if not indices:
        return 0.0
    return sum(float(landmarks[i].get("visibility", 0.0)) for i in indices) / len(indices)


class AngleSmoother:
    """Exponential moving average smoother for noisy joint angle streams."""

    def __init__(self, alpha: float = 0.45):
        self.alpha = max(0.05, min(1.0, float(alpha)))
        self._values: Dict[str, float] = {}

    def update(self, key: str, value: float) -> float:
        if key not in self._values:
            self._values[key] = float(value)
        else:
            prev = self._values[key]
            self._values[key] = self.alpha * float(value) + (1.0 - self.alpha) * prev
        return self._values[key]

    def get(self, key: str) -> Optional[float]:
        return self._values.get(key)

    def reset(self) -> None:
        self._values.clear()


class BaseExercise(ABC):
    """Abstract base class for state-machine-based exercise detectors."""

    exercise_key: str = "base"
    exercise_name: str = "Base Exercise"

    def __init__(self, thresholds: Optional[Dict] = None, min_visibility: float = 0.55):
        self.thresholds: Dict = dict(thresholds or {})
        self.min_visibility = float(min_visibility)
        self.smoother = AngleSmoother(self.thresholds.get("smoothing_alpha", 0.45))
        self.reps: int = 0
        self.phase: str = "ready"
        self.last_rep_time: float = 0.0
        self._phase_streak: Dict[str, int] = {}

    def reset(self) -> None:
        """Reset detector counters, smoothing history, and state machine."""
        self.reps = 0
        self.phase = "ready"
        self.last_rep_time = 0.0
        self._phase_streak.clear()
        self.smoother.reset()

    def _confirm_condition(self, name: str, active: bool, required_frames: Optional[int] = None) -> bool:
        """Debounce transient noise by requiring a condition for N consecutive frames."""
        needed = required_frames if required_frames is not None else int(self.thresholds.get("min_phase_frames", 2))
        if active:
            self._phase_streak[name] = self._phase_streak.get(name, 0) + 1
        else:
            self._phase_streak[name] = 0
        return self._phase_streak[name] >= max(1, needed)

    def _can_count_rep(self, now: Optional[float] = None) -> bool:
        """Prevent duplicate rapid rep counts via minimum cycle interval."""
        ts = time.monotonic() if now is None else now
        min_interval = float(self.thresholds.get("min_rep_interval_sec", 0.6))
        return (ts - self.last_rep_time) >= min_interval

    def _record_rep(self, now: Optional[float] = None) -> None:
        ts = time.monotonic() if now is None else now
        self.reps += 1
        self.last_rep_time = ts

    def _empty_result(
        self,
        message: str,
        level: str = "warning",
        phase: Optional[str] = None,
    ) -> Dict:
        return {
            "exercise_key": self.exercise_key,
            "exercise_name": self.exercise_name,
            "reps": self.reps,
            "phase": phase or self.phase,
            "primary_angle": None,
            "secondary_angle": None,
            "angles": {},
            "progress": 0.0,
            "side_used": None,
            "landmarks_valid": False,
            "rep_completed": False,
            "partial_detected": False,
            "feedback": [message],
            "feedback_level": level,
            "disclaimer": FORM_DISCLAIMER,
        }

    @abstractmethod
    def process(self, landmarks: List[Dict], timestamp: Optional[float] = None) -> Dict:
        """Process one frame of 33 normalized pose landmarks and return tracking state."""
        raise NotImplementedError

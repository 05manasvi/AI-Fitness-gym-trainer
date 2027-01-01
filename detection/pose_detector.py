"""MediaPipe Pose Landmarker wrapper with thread-safe frame inference."""

import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Standard 33-point MediaPipe Pose skeleton connections for client rendering
POSE_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]


class PoseDetector:
    """Wraps MediaPipe PoseLandmarker (Tasks API) with clean status & error reporting."""

    def __init__(
        self,
        model_path: str,
        min_detection_confidence: float = 0.55,
        min_presence_confidence: float = 0.55,
        min_tracking_confidence: float = 0.55,
    ):
        self.model_path = Path(model_path)
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_presence_confidence = float(min_presence_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)

        self._lock = threading.Lock()
        self._backend: Optional[str] = None
        self._landmarker = None
        self._mp = None
        self.ready: bool = False
        self.error: Optional[str] = None

        self._initialize()

    def _initialize(self) -> None:
        try:
            import mediapipe as mp
        except ImportError:
            self.ready = False
            self.error = (
                "MediaPipe is not installed in this Python environment. "
                "Install dependencies with: pip install -r requirements.txt"
            )
            return

        self._mp = mp

        # Prefer the modern MediaPipe Tasks API (PoseLandmarker)
        if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision") and hasattr(mp.tasks.vision, "PoseLandmarker"):
            if self.model_path.exists() and self.model_path.stat().st_size > 0:
                try:
                    BaseOptions = mp.tasks.BaseOptions
                    PoseLandmarker = mp.tasks.vision.PoseLandmarker
                    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
                    RunningMode = mp.tasks.vision.RunningMode

                    options = PoseLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=str(self.model_path)),
                        running_mode=RunningMode.IMAGE,
                        num_poses=1,
                        min_pose_detection_confidence=self.min_detection_confidence,
                        min_pose_presence_confidence=self.min_presence_confidence,
                        min_tracking_confidence=self.min_tracking_confidence,
                        output_segmentation_masks=False,
                    )
                    self._landmarker = PoseLandmarker.create_from_options(options)
                    self._backend = "tasks_pose_landmarker"
                    self.ready = True
                    self.error = None
                    return
                except Exception as exc:
                    self.error = f"Failed to load MediaPipe PoseLandmarker model: {exc}"
            else:
                self.error = (
                    f"MediaPipe PoseLandmarker model file not found at '{self.model_path}'. "
                    "Download 'pose_landmarker_lite.task' into the models/ folder (see README.md)."
                )

        # Compatibility fallback if legacy mp.solutions.pose is available
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "pose"):
            try:
                self._landmarker = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=1,
                    enable_segmentation=False,
                    smooth_landmarks=True,
                    min_detection_confidence=self.min_detection_confidence,
                    min_tracking_confidence=self.min_tracking_confidence,
                )
                self._backend = "solutions_pose"
                self.ready = True
                self.error = None
                return
            except Exception as exc:
                self.error = f"Failed to initialize MediaPipe Pose: {exc}"

        self.ready = False
        if not self.error:
            self.error = "No compatible MediaPipe Pose API was found in the installed package."

    def get_status(self) -> Dict:
        """Return detector health metadata for frontend status badges."""
        return {
            "ready": self.ready,
            "backend": self._backend,
            "model_path": str(self.model_path),
            "model_exists": self.model_path.exists(),
            "error": self.error,
        }

    def detect(self, bgr_frame: np.ndarray) -> Dict:
        """Detect pose landmarks in a BGR OpenCV image frame."""
        if not self.ready or self._landmarker is None:
            return {
                "ok": False,
                "pose_detected": False,
                "landmarks": [],
                "connections": POSE_CONNECTIONS,
                "error": self.error or "Pose detector is not initialized.",
            }

        if bgr_frame is None or bgr_frame.size == 0:
            return {
                "ok": False,
                "pose_detected": False,
                "landmarks": [],
                "connections": POSE_CONNECTIONS,
                "error": "Empty video frame received.",
            }

        try:
            import cv2

            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            rgb_contiguous = np.ascontiguousarray(rgb_frame)

            with self._lock:
                if self._backend == "tasks_pose_landmarker":
                    mp_image = self._mp.Image(
                        image_format=self._mp.ImageFormat.SRGB,
                        data=rgb_contiguous,
                    )
                    result = self._landmarker.detect(mp_image)
                    if not result.pose_landmarks:
                        return {
                            "ok": True,
                            "pose_detected": False,
                            "landmarks": [],
                            "connections": POSE_CONNECTIONS,
                            "error": None,
                        }
                    raw_landmarks = result.pose_landmarks[0]
                    landmarks = [
                        {
                            "x": round(float(lm.x), 5),
                            "y": round(float(lm.y), 5),
                            "z": round(float(lm.z), 5),
                            "visibility": round(float(getattr(lm, "visibility", 1.0)), 4),
                        }
                        for lm in raw_landmarks
                    ]
                else:
                    result = self._landmarker.process(rgb_contiguous)
                    if not result.pose_landmarks:
                        return {
                            "ok": True,
                            "pose_detected": False,
                            "landmarks": [],
                            "connections": POSE_CONNECTIONS,
                            "error": None,
                        }
                    raw_landmarks = result.pose_landmarks.landmark
                    landmarks = [
                        {
                            "x": round(float(lm.x), 5),
                            "y": round(float(lm.y), 5),
                            "z": round(float(lm.z), 5),
                            "visibility": round(float(lm.visibility), 4),
                        }
                        for lm in raw_landmarks
                    ]

            return {
                "ok": True,
                "pose_detected": True,
                "landmarks": landmarks,
                "connections": POSE_CONNECTIONS,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "pose_detected": False,
                "landmarks": [],
                "connections": POSE_CONNECTIONS,
                "error": f"Pose inference error: {exc}",
            }

    def close(self) -> None:
        with self._lock:
            if self._landmarker is not None and hasattr(self._landmarker, "close"):
                try:
                    self._landmarker.close()
                except Exception:
                    pass
            self._landmarker = None
            self.ready = False

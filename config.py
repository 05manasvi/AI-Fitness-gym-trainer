import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INSTANCE_DIR = BASE_DIR / "instance"
MODELS_DIR = BASE_DIR / "models"


def _load_or_create_secret_key() -> str:
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    key_file = INSTANCE_DIR / ".secret_key"
    if key_file.exists():
        stored = key_file.read_text(encoding="utf-8").strip()
        if len(stored) >= 32:
            return stored
    generated = secrets.token_hex(32)
    key_file.write_text(generated, encoding="utf-8")
    return generated


class Config:
    SECRET_KEY = os.environ.get("FITAI_SECRET_KEY") or _load_or_create_secret_key()
    DATABASE_PATH = str(INSTANCE_DIR / "fitai.db")
    POSE_MODEL_PATH = str(MODELS_DIR / "pose_landmarker_lite.task")
    POSE_MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    )

    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    MAX_CONTENT_LENGTH = 8 * 1024 * 1024  # 8 MB max frame payload

    # MediaPipe detection thresholds (configurable)
    MIN_POSE_DETECTION_CONFIDENCE = 0.55
    MIN_POSE_PRESENCE_CONFIDENCE = 0.55
    MIN_TRACKING_CONFIDENCE = 0.55
    MIN_LANDMARK_VISIBILITY = 0.55

    # Default workout targets
    DEFAULT_TARGET_REPS = 10
    DEFAULT_TARGET_SETS = 3
    DEFAULT_REST_SECONDS = 30

    # Configurable exercise thresholds (angles in degrees, ratios dimensionless)
    EXERCISE_THRESHOLDS = {
        "squats": {
            "standing_knee_angle": 160.0,
            "squat_knee_angle": 100.0,
            "deep_squat_knee_angle": 85.0,
            "partial_warning_angle": 128.0,
            "min_hip_angle_bottom": 50.0,
            "max_torso_lean_deg": 52.0,
            "smoothing_alpha": 0.45,
            "min_phase_frames": 2,
            "min_rep_interval_sec": 0.7,
        },
        "pushups": {
            "up_elbow_angle": 158.0,
            "down_elbow_angle": 95.0,
            "partial_warning_angle": 125.0,
            "min_body_line_angle": 145.0,
            "smoothing_alpha": 0.45,
            "min_phase_frames": 2,
            "min_rep_interval_sec": 0.65,
        },
        "biceps_curls": {
            "down_elbow_angle": 140.0,
            "up_elbow_angle": 65.0,
            "partial_warning_angle": 95.0,
            "max_upper_arm_swing_deg": 40.0,
            "smoothing_alpha": 0.5,
            "min_phase_frames": 2,
            "min_rep_interval_sec": 0.55,
        },
        "shoulder_press": {
            "down_elbow_angle": 100.0,
            "up_elbow_angle": 158.0,
            "partial_warning_angle": 128.0,
            "wrist_above_shoulder_margin": 0.04,
            "smoothing_alpha": 0.45,
            "min_phase_frames": 2,
            "min_rep_interval_sec": 0.65,
        },
        "lunges": {
            "standing_knee_angle": 158.0,
            "lunge_front_knee_angle": 105.0,
            "lunge_back_knee_angle": 118.0,
            "partial_warning_angle": 132.0,
            "min_leg_separation_ratio": 0.14,
            "smoothing_alpha": 0.45,
            "min_phase_frames": 2,
            "min_rep_interval_sec": 0.75,
        },
    }

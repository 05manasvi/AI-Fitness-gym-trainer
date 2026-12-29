"""Exercise catalog, detector factory, and live set/rep session tracker."""

import time
from typing import Dict, List, Optional, Type

from detection.base_exercise import BaseExercise, FORM_DISCLAIMER
from detection.biceps_curl import BicepsCurlDetector
from detection.lunges import LungesDetector
from detection.pushup import PushupDetector
from detection.shoulder_press import ShoulderPressDetector
from detection.squat import SquatDetector


EXERCISE_CLASSES: Dict[str, Type[BaseExercise]] = {
    "squats": SquatDetector,
    "pushups": PushupDetector,
    "biceps_curls": BicepsCurlDetector,
    "shoulder_press": ShoulderPressDetector,
    "lunges": LungesDetector,
}

EXERCISE_CATALOG: List[Dict] = [
    {
        "key": "squats",
        "name": "Squats",
        "category": "Lower Body",
        "muscles": "Quads, Glutes, Hamstrings, Core",
        "difficulty": "Beginner – Intermediate",
        "camera_tip": "Stand 6–8 ft back showing full body from front or 45° angle.",
        "short_description": "Build lower-body strength with hip-knee-ankle depth tracking and torso-lean guidance.",
        "instructions": [
            "Stand with feet shoulder-width apart and toes slightly angled outward.",
            "Keep your chest proud, brace your core, and initiate the movement by pushing hips back.",
            "Lower smoothly until your knees reach approximately 90–100°.",
            "Drive through your heels back to a tall standing position to count the rep.",
        ],
    },
    {
        "key": "pushups",
        "name": "Push-ups",
        "category": "Upper Body",
        "muscles": "Chest, Triceps, Shoulders, Core",
        "difficulty": "Beginner – Intermediate",
        "camera_tip": "Position camera to your side so shoulders, elbows, wrists, and hips are visible.",
        "short_description": "Track upper-body pressing depth and approximate plank alignment in real time.",
        "instructions": [
            "Set up in a straight plank position with hands slightly wider than shoulders.",
            "Keep your hips aligned with your shoulders and ankles without sagging or piking.",
            "Lower your chest smoothly until your elbow angle reaches roughly 90–95°.",
            "Press firmly through your palms back to full arm extension to finish the rep.",
        ],
    },
    {
        "key": "biceps_curls",
        "name": "Biceps Curls",
        "category": "Arms",
        "muscles": "Biceps, Brachialis, Forearms",
        "difficulty": "Beginner",
        "camera_tip": "Face the camera or stand slightly angled showing shoulders, elbows, and wrists.",
        "short_description": "Count clean curls with full extension, peak flexion, and elbow-swing guidance.",
        "instructions": [
            "Stand tall with arms extended down at your sides holding dumbbells or resistance.",
            "Keep your elbows tucked close to your ribcage throughout the movement.",
            "Curl the weight upward until elbow flexion reaches roughly 55° or tighter.",
            "Lower slowly back to full arm extension (~150°+) before starting the next rep.",
        ],
    },
    {
        "key": "shoulder_press",
        "name": "Shoulder Press",
        "category": "Shoulders",
        "muscles": "Deltoids, Triceps, Upper Back",
        "difficulty": "Intermediate",
        "camera_tip": "Face the camera and leave enough headroom above your head for full overhead reach.",
        "short_description": "Verify full overhead wrist elevation and elbow lockout on every press.",
        "instructions": [
            "Start with hands at shoulder height and elbows bent near 90°.",
            "Brace your core and keep ribs stacked over your hips.",
            "Press straight overhead until arms fully extend and wrists clear shoulder height.",
            "Lower under control back to shoulder level to complete the repetition.",
        ],
    },
    {
        "key": "lunges",
        "name": "Lunges",
        "category": "Lower Body",
        "muscles": "Quads, Glutes, Hamstrings, Stabilizers",
        "difficulty": "Intermediate",
        "camera_tip": "Angle yourself 45° or sideways so both legs and stride separation are clearly visible.",
        "short_description": "Monitor split-stance knee angles and left/right leg balance automatically.",
        "instructions": [
            "Start standing upright with both knees extended.",
            "Step forward or backward into a wide split stance.",
            "Lower straight down until front knee reaches ~90–105° and back knee drops below ~118°.",
            "Drive back to tall standing posture; alternating left and right legs is tracked automatically.",
        ],
    },
]

EXERCISE_MAP: Dict[str, Dict] = {item["key"]: item for item in EXERCISE_CATALOG}


def get_exercise_info(exercise_key: str) -> Optional[Dict]:
    return EXERCISE_MAP.get(exercise_key)


def create_detector(exercise_key: str, thresholds_map: Optional[Dict] = None, min_visibility: float = 0.55) -> BaseExercise:
    if exercise_key not in EXERCISE_CLASSES:
        raise ValueError(f"Unsupported exercise: {exercise_key}")
    cls = EXERCISE_CLASSES[exercise_key]
    thresholds = (thresholds_map or {}).get(exercise_key)
    return cls(thresholds=thresholds, min_visibility=min_visibility)


class WorkoutTracker:
    """Manages active workout state: reps, sets, rest timer, pause/resume, and duration."""

    def __init__(
        self,
        exercise_key: str,
        target_reps: int = 10,
        target_sets: int = 3,
        rest_seconds: int = 30,
        thresholds_map: Optional[Dict] = None,
        min_visibility: float = 0.55,
    ):
        if exercise_key not in EXERCISE_MAP:
            raise ValueError(f"Unknown exercise: {exercise_key}")
        self.exercise_key = exercise_key
        self.exercise_name = EXERCISE_MAP[exercise_key]["name"]
        self.target_reps = max(1, min(200, int(target_reps)))
        self.target_sets = max(1, min(20, int(target_sets)))
        self.rest_seconds = max(0, min(300, int(rest_seconds)))

        self.detector = create_detector(exercise_key, thresholds_map=thresholds_map, min_visibility=min_visibility)

        self.status: str = "idle"  # idle | active | resting | paused | completed
        self.resume_status: str = "active"
        self.current_set: int = 1
        self.completed_sets: int = 0
        self.reps_in_current_set: int = 0
        self.total_reps: int = 0

        self._active_started_at: Optional[float] = None
        self._accumulated_duration: float = 0.0
        self._rest_ends_at: Optional[float] = None
        self._rest_remaining_on_pause: float = 0.0

    def start(self) -> Dict:
        now = time.monotonic()
        if self.status in ("idle", "completed"):
            self.detector.reset()
            self.current_set = 1
            self.completed_sets = 0
            self.reps_in_current_set = 0
            self.total_reps = 0
            self._accumulated_duration = 0.0
            self._active_started_at = now
            self._rest_ends_at = None
            self.status = "active"
        elif self.status == "paused":
            self.resume()
        return self.get_state()

    def pause(self) -> Dict:
        if self.status in ("active", "resting"):
            now = time.monotonic()
            if self._active_started_at is not None:
                self._accumulated_duration += max(0.0, now - self._active_started_at)
                self._active_started_at = None
            if self.status == "resting" and self._rest_ends_at is not None:
                self._rest_remaining_on_pause = max(0.0, self._rest_ends_at - now)
                self._rest_ends_at = None
            self.resume_status = self.status
            self.status = "paused"
        return self.get_state()

    def resume(self) -> Dict:
        if self.status == "paused":
            now = time.monotonic()
            self._active_started_at = now
            if self.resume_status == "resting" and self._rest_remaining_on_pause > 0:
                self._rest_ends_at = now + self._rest_remaining_on_pause
                self._rest_remaining_on_pause = 0.0
                self.status = "resting"
            else:
                self.status = "active"
        return self.get_state()

    def skip_rest(self) -> Dict:
        if self.status == "resting":
            self._rest_ends_at = None
            self.status = "active"
            self.detector.reset()
        elif self.status == "paused" and self.resume_status == "resting":
            self._rest_remaining_on_pause = 0.0
            self.resume_status = "active"
            self.detector.reset()
        return self.get_state()

    def reset(self) -> Dict:
        self.detector.reset()
        self.status = "idle"
        self.resume_status = "active"
        self.current_set = 1
        self.completed_sets = 0
        self.reps_in_current_set = 0
        self.total_reps = 0
        self._active_started_at = None
        self._accumulated_duration = 0.0
        self._rest_ends_at = None
        self._rest_remaining_on_pause = 0.0
        return self.get_state()

    def finish(self) -> Dict:
        now = time.monotonic()
        if self._active_started_at is not None:
            self._accumulated_duration += max(0.0, now - self._active_started_at)
            self._active_started_at = None
        if self.reps_in_current_set > 0 and self.status != "completed":
            # Count any partially finished set with reps > 0 in completed sets only if target reached
            if self.reps_in_current_set >= self.target_reps:
                self.completed_sets = min(self.target_sets, self.completed_sets + 1)
        self.status = "completed"
        self._rest_ends_at = None
        return self.get_state()

    def get_duration_seconds(self) -> int:
        total = self._accumulated_duration
        if self._active_started_at is not None:
            total += max(0.0, time.monotonic() - self._active_started_at)
        return int(round(total))

    def get_rest_remaining(self) -> int:
        if self.status == "resting" and self._rest_ends_at is not None:
            return max(0, int(round(self._rest_ends_at - time.monotonic())))
        if self.status == "paused" and self.resume_status == "resting":
            return max(0, int(round(self._rest_remaining_on_pause)))
        return 0

    def process_landmarks(self, landmarks: List[Dict]) -> Dict:
        now = time.monotonic()

        # Advance out of rest period automatically when countdown ends
        if self.status == "resting":
            remaining = self.get_rest_remaining()
            if remaining <= 0:
                self._rest_ends_at = None
                self.status = "active"
                self.detector.reset()
            else:
                state = self.get_state()
                state.update({
                    "phase": "rest",
                    "primary_angle": None,
                    "secondary_angle": None,
                    "angles": {},
                    "progress": 1.0,
                    "landmarks_valid": bool(landmarks),
                    "rep_completed": False,
                    "partial_detected": False,
                    "feedback": [f"Rest period: {remaining}s remaining before Set {self.current_set}."],
                    "feedback_level": "info",
                    "disclaimer": FORM_DISCLAIMER,
                })
                return state

        # Do not count reps while idle, paused, or completed
        if self.status != "active":
            state = self.get_state()
            msg_map = {
                "idle": "Press Start to begin tracking repetitions.",
                "paused": "Workout paused. Press Resume to continue tracking.",
                "completed": "Workout complete! Save your session to record progress.",
            }
            state.update({
                "phase": self.status,
                "primary_angle": None,
                "secondary_angle": None,
                "angles": {},
                "progress": 0.0,
                "landmarks_valid": bool(landmarks),
                "rep_completed": False,
                "partial_detected": False,
                "feedback": [msg_map.get(self.status, "Tracking inactive.")],
                "feedback_level": "info",
                "disclaimer": FORM_DISCLAIMER,
            })
            return state

        det = self.detector.process(landmarks, timestamp=now)
        if det.get("rep_completed"):
            self.reps_in_current_set += 1
            self.total_reps += 1

            if self.reps_in_current_set >= self.target_reps:
                self.completed_sets += 1
                if self.current_set >= self.target_sets:
                    self.finish()
                    det["feedback"].append(
                        f"Awesome work! All {self.target_sets} sets completed ({self.total_reps} total reps)."
                    )
                    det["feedback_level"] = "good"
                else:
                    self.current_set += 1
                    self.reps_in_current_set = 0
                    if self.rest_seconds > 0:
                        self.status = "resting"
                        self._rest_ends_at = now + self.rest_seconds
                        det["feedback"].append(
                            f"Set {self.completed_sets} complete! Rest {self.rest_seconds}s before Set {self.current_set}."
                        )
                    else:
                        self.detector.reset()
                        det["feedback"].append(f"Set {self.completed_sets} complete! Starting Set {self.current_set}.")
                    det["feedback_level"] = "good"

        result = self.get_state()
        result.update(det)
        # Ensure session-level counters are authoritative
        result["reps"] = self.reps_in_current_set
        result["total_reps"] = self.total_reps
        result["current_set"] = self.current_set
        result["completed_sets"] = self.completed_sets
        result["workout_status"] = self.status
        return result

    def get_state(self) -> Dict:
        return {
            "exercise_key": self.exercise_key,
            "exercise_name": self.exercise_name,
            "workout_status": self.status,
            "reps": self.reps_in_current_set,
            "total_reps": self.total_reps,
            "current_set": self.current_set,
            "completed_sets": self.completed_sets,
            "target_reps": self.target_reps,
            "target_sets": self.target_sets,
            "rest_seconds": self.rest_seconds,
            "rest_remaining": self.get_rest_remaining(),
            "duration_seconds": self.get_duration_seconds(),
            "workout_complete": self.status == "completed",
        }

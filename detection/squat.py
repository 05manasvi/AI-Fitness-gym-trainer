
"""Squat detection module using hip, knee, and ankle landmark geometry."""

from typing import Dict, List, Optional

from detection.base_exercise import (
    FORM_DISCLAIMER,
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    BaseExercise,
    all_visible,
    average_visibility,
    calculate_angle,
    calculate_angle_with_vertical,
)


class SquatDetector(BaseExercise):
    """Detects complete squat cycles with depth, torso-lean, and partial-rep checks."""

    exercise_key = "squats"
    exercise_name = "Squats"

    def __init__(self, thresholds: Optional[Dict] = None, min_visibility: float = 0.55):
        defaults = {
            "standing_knee_angle": 160.0,
            "squat_knee_angle": 100.0,
            "deep_squat_knee_angle": 85.0,
            "partial_warning_angle": 128.0,
            "min_hip_angle_bottom": 50.0,
            "max_torso_lean_deg": 52.0,
            "smoothing_alpha": 0.45,
            "min_phase_frames": 2,
            "min_rep_interval_sec": 0.7,
        }
        if thresholds:
            defaults.update(thresholds)
        super().__init__(defaults, min_visibility=min_visibility)
        self._min_knee_in_cycle: float = 180.0
        self._reached_bottom: bool = False
        self._started_descent: bool = False

    def reset(self) -> None:
        super().reset()
        self._min_knee_in_cycle = 180.0
        self._reached_bottom = False
        self._started_descent = False

    def process(self, landmarks: List[Dict], timestamp: Optional[float] = None) -> Dict:
        left_ok = all_visible(
            landmarks, (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE), self.min_visibility
        )
        right_ok = all_visible(
            landmarks, (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE), self.min_visibility
        )

        if not left_ok and not right_ok:
            return self._empty_result(
                "Hips, knees, or ankles are not clearly visible. "
                "Step back so your full legs fit in the frame."
            )

        left_knee_angle = None
        right_knee_angle = None
        left_hip_angle = None
        right_hip_angle = None
        torso_lean = None

        if left_ok:
            left_knee_angle = calculate_angle(
                landmarks[LEFT_HIP], landmarks[LEFT_KNEE], landmarks[LEFT_ANKLE]
            )
            if all_visible(
                landmarks, (LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE), self.min_visibility
            ):
                left_hip_angle = calculate_angle(
                    landmarks[LEFT_SHOULDER], landmarks[LEFT_HIP], landmarks[LEFT_KNEE]
                )

        if right_ok:
            right_knee_angle = calculate_angle(
                landmarks[RIGHT_HIP], landmarks[RIGHT_KNEE], landmarks[RIGHT_ANKLE]
            )
            if all_visible(
                landmarks, (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE), self.min_visibility
            ):
                right_hip_angle = calculate_angle(
                    landmarks[RIGHT_SHOULDER],
                    landmarks[RIGHT_HIP],
                    landmarks[RIGHT_KNEE],
                )

        if left_ok and right_ok:
            raw_knee = (left_knee_angle + right_knee_angle) / 2.0
            side_used = "both"
            if left_hip_angle is not None and right_hip_angle is not None:
                raw_hip = (left_hip_angle + right_hip_angle) / 2.0
            else:
                raw_hip = (
                    left_hip_angle if left_hip_angle is not None else right_hip_angle
                )
        elif left_ok:
            raw_knee = left_knee_angle
            raw_hip = left_hip_angle
            side_used = "left"
        else:
            raw_knee = right_knee_angle
            raw_hip = right_hip_angle
            side_used = "right"

        knee_angle = self.smoother.update("knee", raw_knee)
        hip_angle = (
            self.smoother.update("hip", raw_hip) if raw_hip is not None else None
        )

        # Torso lean estimate relative to vertical
        if all_visible(
            landmarks, (LEFT_SHOULDER, LEFT_HIP), self.min_visibility
        ) and all_visible(landmarks, (RIGHT_SHOULDER, RIGHT_HIP), self.min_visibility):
            left_vis = average_visibility(landmarks, (LEFT_SHOULDER, LEFT_HIP))
            right_vis = average_visibility(landmarks, (RIGHT_SHOULDER, RIGHT_HIP))
            if left_vis >= right_vis:
                torso_lean = calculate_angle_with_vertical(
                    landmarks[LEFT_SHOULDER], landmarks[LEFT_HIP]
                )
            else:
                torso_lean = calculate_angle_with_vertical(
                    landmarks[RIGHT_SHOULDER], landmarks[RIGHT_HIP]
                )
        elif all_visible(landmarks, (LEFT_SHOULDER, LEFT_HIP), self.min_visibility):
            torso_lean = calculate_angle_with_vertical(
                landmarks[LEFT_SHOULDER], landmarks[LEFT_HIP]
            )
        elif all_visible(landmarks, (RIGHT_SHOULDER, RIGHT_HIP), self.min_visibility):
            torso_lean = calculate_angle_with_vertical(
                landmarks[RIGHT_SHOULDER], landmarks[RIGHT_HIP]
            )

        if torso_lean is not None:
            torso_lean = self.smoother.update("torso_lean", torso_lean)

        standing_thr = float(self.thresholds["standing_knee_angle"])
        bottom_thr = float(self.thresholds["squat_knee_angle"])
        partial_thr = float(self.thresholds["partial_warning_angle"])
        max_lean = float(self.thresholds["max_torso_lean_deg"])

        is_standing = self._confirm_condition("standing", knee_angle >= standing_thr)
        is_bottom = self._confirm_condition("bottom", knee_angle <= bottom_thr)

        feedback: List[str] = []
        feedback_level = "info"
        rep_completed = False
        partial_detected = False

        if self.phase == "ready":
            if is_standing:
                self.phase = "standing"
                self._min_knee_in_cycle = 180.0
                self._reached_bottom = False
                self._started_descent = False
                feedback.append(
                    "Standing position locked. Begin lowering into your squat."
                )
                feedback_level = "good"
            else:
                feedback.append(
                    "Stand tall with knees straight to start tracking squats."
                )

        elif self.phase == "standing":
            if knee_angle < standing_thr - 12:
                self.phase = "descending"
                self._started_descent = True
                self._min_knee_in_cycle = knee_angle
                feedback.append(
                    "Descending — keep your chest proud and hips moving back."
                )
            else:
                feedback.append("Ready. Lower slowly until your knees reach ~90-100°.")
                feedback_level = "good"

        elif self.phase == "descending":
            self._min_knee_in_cycle = min(self._min_knee_in_cycle, knee_angle)
            if is_bottom:
                self.phase = "bottom"
                self._reached_bottom = True
                feedback.append("Great squat depth! Drive up through your heels.")
                feedback_level = "good"
            elif is_standing and self._started_descent:
                if self._min_knee_in_cycle <= partial_thr:
                    partial_detected = True
                    feedback.append(
                        f"Incomplete squat "
                        f"(lowest knee angle ~{round(self._min_knee_in_cycle)}°). "
                        f"Lower past {int(bottom_thr)}° to count the rep."
                    )
                    feedback_level = "warning"
                else:
                    feedback.append(
                        "Stand steady, then perform a full squat down and up."
                    )
                self.phase = "standing"
                self._started_descent = False
                self._min_knee_in_cycle = 180.0
            else:
                feedback.append("Keep lowering smoothly until knees reach ~90-100°.")

        elif self.phase == "bottom":
            self._min_knee_in_cycle = min(self._min_knee_in_cycle, knee_angle)
            if knee_angle > bottom_thr + 10:
                self.phase = "ascending"
                feedback.append("Pushing up — extend hips and knees fully.")
            else:
                feedback.append("Good depth. Now drive back up to standing.")
                feedback_level = "good"

        elif self.phase == "ascending":
            if is_standing:
                if self._reached_bottom and self._can_count_rep(timestamp):
                    self._record_rep(timestamp)
                    rep_completed = True
                    feedback.append(
                        f"Rep {self.reps} counted! Full squat cycle completed."
                    )
                    feedback_level = "good"
                elif self._reached_bottom:
                    feedback.append(
                        "Slow down slightly between reps for accurate tracking."
                    )
                    feedback_level = "warning"
                self.phase = "standing"
                self._reached_bottom = False
                self._started_descent = False
                self._min_knee_in_cycle = 180.0
            elif is_bottom:
                self.phase = "bottom"
                feedback.append("Hold stable, then drive straight up.")
            else:
                feedback.append(
                    "Keep rising to full standing posture to finish the rep."
                )

        # Form guidance checks (approximate landmark-based)
        if (
            torso_lean is not None
            and torso_lean > max_lean
            and self.phase in ("descending", "bottom", "ascending")
        ):
            feedback.append(
                "Approximate posture tip: your torso leans far forward; "
                "try keeping your chest upright."
            )
            if feedback_level == "info":
                feedback_level = "warning"

        # Approximate knee-valgus check in frontal view
        if left_ok and right_ok and self.phase in ("descending", "bottom"):
            ankle_span = abs(landmarks[LEFT_ANKLE]["x"] - landmarks[RIGHT_ANKLE]["x"])
            knee_span = abs(landmarks[LEFT_KNEE]["x"] - landmarks[RIGHT_KNEE]["x"])
            if ankle_span > 0.08 and knee_span < ankle_span * 0.65:
                feedback.append(
                    "Approximate posture tip: knees appear to drift inward; "
                    "push them slightly outward."
                )
                feedback_level = "warning"

        # Normalized depth progress (0 at standing, 1 at bottom)
        span = max(1.0, standing_thr - bottom_thr)
        progress = max(0.0, min(1.0, (standing_thr - knee_angle) / span))

        return {
            "exercise_key": self.exercise_key,
            "exercise_name": self.exercise_name,
            "reps": self.reps,
            "phase": self.phase,
            "primary_angle": round(knee_angle, 1),
            "secondary_angle": round(hip_angle, 1) if hip_angle is not None else None,
            "angles": {
                "knee": round(knee_angle, 1),
                "hip": round(hip_angle, 1) if hip_angle is not None else None,
                "torso_lean": round(torso_lean, 1) if torso_lean is not None else None,
            },
            "progress": round(progress, 3),
            "side_used": side_used,
            "landmarks_valid": True,
            "rep_completed": rep_completed,
            "partial_detected": partial_detected,
            "feedback": feedback or ["Tracking squats."],
            "feedback_level": feedback_level,
            "disclaimer": FORM_DISCLAIMER,
        }

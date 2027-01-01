
"""Lunges detection module tracking both legs, knee angles, and split-stance balance."""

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
    calculate_angle,
    distance_2d,
)


class LungesDetector(BaseExercise):
    """Detects complete lunge cycles handling left and right lead legs."""

    exercise_key = "lunges"
    exercise_name = "Lunges"

    def __init__(
        self, thresholds: Optional[Dict] = None, min_visibility: float = 0.55
    ):
        defaults = {
            "standing_knee_angle": 158.0,
            "lunge_front_knee_angle": 105.0,
            "lunge_back_knee_angle": 118.0,
            "partial_warning_angle": 132.0,
            "min_leg_separation_ratio": 0.14,
            "smoothing_alpha": 0.45,
            "min_phase_frames": 2,
            "min_rep_interval_sec": 0.75,
        }
        if thresholds:
            defaults.update(thresholds)
        super().__init__(defaults, min_visibility=min_visibility)
        self._min_front_knee_in_cycle: float = 180.0
        self._reached_bottom: bool = False
        self._started_descent: bool = False
        self._active_lead_leg: Optional[str] = None
        self.left_reps: int = 0
        self.right_reps: int = 0

    def reset(self) -> None:
        super().reset()
        self._min_front_knee_in_cycle = 180.0
        self._reached_bottom = False
        self._started_descent = False
        self._active_lead_leg = None
        self.left_reps = 0
        self.right_reps = 0

    def process(
        self, landmarks: List[Dict], timestamp: Optional[float] = None
    ) -> Dict:
        left_ok = all_visible(
            landmarks,
            (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
            self.min_visibility,
        )
        right_ok = all_visible(
            landmarks,
            (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
            self.min_visibility,
        )

        if not left_ok or not right_ok:
            return self._empty_result(
                "Both legs (hips, knees, ankles) must be visible for lunge "
                "tracking. Step back and angle slightly sideways."
            )

        raw_left_knee = calculate_angle(
            landmarks[LEFT_HIP],
            landmarks[LEFT_KNEE],
            landmarks[LEFT_ANKLE],
        )
        raw_right_knee = calculate_angle(
            landmarks[RIGHT_HIP],
            landmarks[RIGHT_KNEE],
            landmarks[RIGHT_ANKLE],
        )

        left_knee = self.smoother.update("left_knee", raw_left_knee)
        right_knee = self.smoother.update("right_knee", raw_right_knee)

        # Normalize ankle separation against hip-to-ankle or torso length.
        ankle_separation_x = abs(
            landmarks[LEFT_ANKLE]["x"] - landmarks[RIGHT_ANKLE]["x"]
        )
        ankle_separation_y = abs(
            landmarks[LEFT_ANKLE]["y"] - landmarks[RIGHT_ANKLE]["y"]
        )
        ankle_sep = max(ankle_separation_x, ankle_separation_y)

        if all_visible(landmarks, (LEFT_SHOULDER, LEFT_HIP), self.min_visibility):
            scale_ref = max(
                0.12,
                distance_2d(
                    landmarks[LEFT_SHOULDER],
                    landmarks[LEFT_HIP],
                ),
            )
        elif all_visible(
            landmarks, (RIGHT_SHOULDER, RIGHT_HIP), self.min_visibility
        ):
            scale_ref = max(
                0.12,
                distance_2d(
                    landmarks[RIGHT_SHOULDER],
                    landmarks[RIGHT_HIP],
                ),
            )
        else:
            scale_ref = 0.25

        separation_ratio = ankle_sep / scale_ref

        standing_thr = float(self.thresholds["standing_knee_angle"])
        front_thr = float(self.thresholds["lunge_front_knee_angle"])
        back_thr = float(self.thresholds["lunge_back_knee_angle"])
        partial_thr = float(self.thresholds["partial_warning_angle"])
        min_sep = float(self.thresholds["min_leg_separation_ratio"])

        # Identify the front and back knees.
        if left_knee <= right_knee:
            front_angle, back_angle, lead_leg = left_knee, right_knee, "left"
        else:
            front_angle, back_angle, lead_leg = right_knee, left_knee, "right"

        both_standing = self._confirm_condition(
            "standing",
            left_knee >= standing_thr and right_knee >= standing_thr,
        )

        # Require bent knees and stride separation to detect a lunge.
        split_stance_ok = separation_ratio >= min_sep
        in_lunge_bottom = self._confirm_condition(
            "bottom",
            front_angle <= front_thr and back_angle <= back_thr and split_stance_ok,
        )

        feedback: List[str] = []
        feedback_level = "info"
        rep_completed = False
        partial_detected = False

        if self.phase == "ready":
            if both_standing:
                self.phase = "standing"
                self._min_front_knee_in_cycle = 180.0
                self._reached_bottom = False
                self._started_descent = False
                feedback.append(
                    "Standing posture locked. Step forward or back into a lunge."
                )
                feedback_level = "good"
            else:
                feedback.append(
                    "Stand upright with both legs straight to start tracking lunges."
                )

        elif self.phase == "standing":
            if front_angle < standing_thr - 14:
                self.phase = "descending"
                self._started_descent = True
                self._min_front_knee_in_cycle = front_angle
                self._active_lead_leg = lead_leg
                feedback.append(
                    f"Lunging down ({lead_leg} leg). Keep your torso tall."
                )
            else:
                feedback.append(
                    "Ready. Step into a lunge and lower both knees toward ~90°."
                )
                feedback_level = "good"

        elif self.phase == "descending":
            self._min_front_knee_in_cycle = min(
                self._min_front_knee_in_cycle,
                front_angle,
            )
            if in_lunge_bottom:
                self.phase = "bottom"
                self._reached_bottom = True
                self._active_lead_leg = lead_leg
                feedback.append(
                    f"Solid {lead_leg}-leg lunge depth! Push back up to standing."
                )
                feedback_level = "good"
            elif both_standing and self._started_descent:
                if self._min_front_knee_in_cycle <= partial_thr:
                    partial_detected = True
                    feedback.append(
                        f"Incomplete lunge (lowest knee "
                        f"~{round(self._min_front_knee_in_cycle)}°). "
                        "Step into a clear split stance and lower both knees deeper."
                    )
                    feedback_level = "warning"
                else:
                    feedback.append(
                        "Step out wider and bend both knees to complete a lunge."
                    )
                self.phase = "standing"
                self._started_descent = False
                self._min_front_knee_in_cycle = 180.0
                self._active_lead_leg = None
            elif front_angle <= front_thr and not split_stance_ok:
                feedback.append(
                    "Approximate posture tip: widen your stride "
                    "front-to-back for a true lunge stance."
                )
                feedback_level = "warning"
            else:
                feedback.append("Lower both knees steadily toward ~90°.")

        elif self.phase == "bottom":
            self._min_front_knee_in_cycle = min(
                self._min_front_knee_in_cycle,
                front_angle,
            )
            if front_angle > front_thr + 12:
                self.phase = "ascending"
                feedback.append(
                    "Driving back up — return both feet to standing."
                )
            else:
                feedback.append("Good split depth. Push through your front heel.")
                feedback_level = "good"

        elif self.phase == "ascending":
            if both_standing:
                if self._reached_bottom and self._can_count_rep(timestamp):
                    self._record_rep(timestamp)
                    completed_leg = self._active_lead_leg or lead_leg
                    if completed_leg == "left":
                        self.left_reps += 1
                    else:
                        self.right_reps += 1
                    rep_completed = True
                    feedback.append(
                        f"Rep {self.reps} counted ({completed_leg} leg). "
                        f"Balance: L {self.left_reps} / R {self.right_reps}."
                    )
                    feedback_level = "good"
                elif self._reached_bottom:
                    feedback.append("Control your tempo between lunges.")
                    feedback_level = "warning"
                self.phase = "standing"
                self._reached_bottom = False
                self._started_descent = False
                self._min_front_knee_in_cycle = 180.0
                self._active_lead_leg = None
            elif in_lunge_bottom:
                self.phase = "bottom"
                feedback.append("Push smoothly back up to standing.")
            else:
                feedback.append(
                    "Return to tall standing position to finish the rep."
                )

        span = max(1.0, standing_thr - front_thr)
        progress = max(0.0, min(1.0, (standing_thr - front_angle) / span))

        return {
            "exercise_key": self.exercise_key,
            "exercise_name": self.exercise_name,
            "reps": self.reps,
            "phase": self.phase,
            "primary_angle": round(front_angle, 1),
            "secondary_angle": round(back_angle, 1),
            "angles": {
                "left_knee": round(left_knee, 1),
                "right_knee": round(right_knee, 1),
                "separation_ratio": round(separation_ratio, 2),
                "left_reps": self.left_reps,
                "right_reps": self.right_reps,
            },
            "progress": round(progress, 3),
            "side_used": self._active_lead_leg or lead_leg,
            "landmarks_valid": True,
            "rep_completed": rep_completed,
            "partial_detected": partial_detected,
            "feedback": feedback or ["Tracking lunges."],
            "feedback_level": feedback_level,
            "disclaimer": FORM_DISCLAIMER,
        }

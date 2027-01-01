
"""Biceps curls detection module using shoulder, elbow, and wrist landmarks."""

from typing import Dict, List, Optional

from detection.base_exercise import (
    FORM_DISCLAIMER,
    LEFT_ELBOW,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    BaseExercise,
    all_visible,
    average_visibility,
    calculate_angle,
    calculate_angle_with_vertical,
)


class BicepsCurlDetector(BaseExercise):
    """Detect complete biceps curl cycles with elbow-tuck and
    partial-range feedback."""

    exercise_key = "biceps_curls"
    exercise_name = "Biceps Curls"

    def __init__(
        self, thresholds: Optional[Dict] = None, min_visibility: float = 0.55
    ):
        defaults = {
            "down_elbow_angle": 150.0,
            "up_elbow_angle": 55.0,
            "partial_warning_angle": 92.0,
            "max_upper_arm_swing_deg": 38.0,
            "smoothing_alpha": 0.5,
            "min_phase_frames": 2,
            "min_rep_interval_sec": 0.55,
        }
        if thresholds:
            defaults.update(thresholds)
        super().__init__(defaults, min_visibility=min_visibility)
        self._min_elbow_in_cycle: float = 180.0
        self._reached_top: bool = False
        self._started_curl: bool = False

    def reset(self) -> None:
        super().reset()
        self._min_elbow_in_cycle = 180.0
        self._reached_top = False
        self._started_curl = False

    def process(
        self, landmarks: List[Dict], timestamp: Optional[float] = None
    ) -> Dict:
        left_ok = all_visible(
            landmarks, (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST), self.min_visibility
        )
        right_ok = all_visible(
            landmarks, (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST), self.min_visibility
        )

        if not left_ok and not right_ok:
            return self._empty_result(
                "Shoulder, elbow, or wrist landmarks are missing. "
                "Position your upper body clearly in front of the camera."
            )

        if left_ok and right_ok:
            l_vis = average_visibility(
                landmarks, (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST)
            )
            r_vis = average_visibility(
                landmarks, (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST)
            )
            l_angle = calculate_angle(
                landmarks[LEFT_SHOULDER], landmarks[LEFT_ELBOW], landmarks[LEFT_WRIST]
            )
            r_angle = calculate_angle(
                landmarks[RIGHT_SHOULDER],
                landmarks[RIGHT_ELBOW],
                landmarks[RIGHT_WRIST],
            )
            # Average synchronized curls; otherwise track the more flexed arm.
            if abs(l_angle - r_angle) > 40:
                if l_angle < r_angle:
                    raw_elbow = l_angle
                    upper_arm_swing = calculate_angle_with_vertical(
                        landmarks[LEFT_ELBOW], landmarks[LEFT_SHOULDER]
                    )
                    side_used = "left"
                else:
                    raw_elbow = r_angle
                    upper_arm_swing = calculate_angle_with_vertical(
                        landmarks[RIGHT_ELBOW], landmarks[RIGHT_SHOULDER]
                    )
                    side_used = "right"
            else:
                raw_elbow = (l_angle + r_angle) / 2.0
                if l_vis >= r_vis:
                    upper_arm_swing = calculate_angle_with_vertical(
                        landmarks[LEFT_ELBOW], landmarks[LEFT_SHOULDER]
                    )
                else:
                    upper_arm_swing = calculate_angle_with_vertical(
                        landmarks[RIGHT_ELBOW], landmarks[RIGHT_SHOULDER]
                    )
                side_used = "both"
        elif left_ok:
            raw_elbow = calculate_angle(
                landmarks[LEFT_SHOULDER], landmarks[LEFT_ELBOW], landmarks[LEFT_WRIST]
            )
            upper_arm_swing = calculate_angle_with_vertical(
                landmarks[LEFT_ELBOW], landmarks[LEFT_SHOULDER]
            )
            side_used = "left"
        else:
            raw_elbow = calculate_angle(
                landmarks[RIGHT_SHOULDER],
                landmarks[RIGHT_ELBOW],
                landmarks[RIGHT_WRIST],
            )
            upper_arm_swing = calculate_angle_with_vertical(
                landmarks[RIGHT_ELBOW], landmarks[RIGHT_SHOULDER]
            )
            side_used = "right"

        # Convert the upper-arm angle to tilt from the downward position.
        swing_from_down = abs(180.0 - upper_arm_swing)

        elbow_angle = self.smoother.update("elbow", raw_elbow)
        swing_angle = self.smoother.update("upper_arm_swing", swing_from_down)

        down_thr = float(self.thresholds["down_elbow_angle"])
        up_thr = float(self.thresholds["up_elbow_angle"])
        partial_thr = float(self.thresholds["partial_warning_angle"])
        max_swing = float(self.thresholds["max_upper_arm_swing_deg"])

        is_down = self._confirm_condition("down", elbow_angle >= down_thr)
        is_up = self._confirm_condition("up", elbow_angle <= up_thr)

        feedback: List[str] = []
        feedback_level = "info"
        rep_completed = False
        partial_detected = False

        if self.phase == "ready":
            if is_down:
                self.phase = "down"
                self._min_elbow_in_cycle = 180.0
                self._reached_top = False
                self._started_curl = False
                feedback.append(
                    "Starting position locked. Curl upward keeping your elbows tucked."
                )
                feedback_level = "good"
            else:
                feedback.append(
                    "Extend your arms downward to begin tracking biceps curls."
                )

        elif self.phase == "down":
            if elbow_angle < down_thr - 12:
                self.phase = "curling"
                self._started_curl = True
                self._min_elbow_in_cycle = elbow_angle
                feedback.append("Curling up — squeeze at the top.")
            else:
                feedback.append("Arms extended. Begin your curl.")
                feedback_level = "good"

        elif self.phase == "curling":
            self._min_elbow_in_cycle = min(self._min_elbow_in_cycle, elbow_angle)
            if is_up:
                self.phase = "top"
                self._reached_top = True
                feedback.append("Full curl peak! Lower slowly with control.")
                feedback_level = "good"
            elif is_down and self._started_curl:
                if self._min_elbow_in_cycle <= partial_thr:
                    partial_detected = True
                    feedback.append(
                        f"Incomplete curl (min elbow "
                        f"~{round(self._min_elbow_in_cycle)}°). "
                        f"Curl higher past {int(up_thr)}° to count the rep."
                    )
                    feedback_level = "warning"
                else:
                    feedback.append(
                        "Curl all the way up toward your shoulder for a full rep."
                    )
                self.phase = "down"
                self._started_curl = False
                self._min_elbow_in_cycle = 180.0
            else:
                feedback.append("Keep curling upward toward your shoulders.")

        elif self.phase == "top":
            self._min_elbow_in_cycle = min(self._min_elbow_in_cycle, elbow_angle)
            if is_down and self._reached_top:
                if self._can_count_rep(timestamp):
                    self._record_rep(timestamp)
                    rep_completed = True
                    feedback.append(
                        f"Rep {self.reps} counted! Controlled curl completed."
                    )
                    feedback_level = "good"
                else:
                    feedback.append(
                        "Control the tempo between curls for accurate counting."
                    )
                    feedback_level = "warning"
                self.phase = "down"
                self._reached_top = False
                self._started_curl = False
                self._min_elbow_in_cycle = 180.0
            elif elbow_angle > up_thr + 10:
                self.phase = "lowering"
                feedback.append("Lowering — extend your elbow fully to count the rep.")
            else:
                feedback.append(
                    "Peak contraction reached. Lower smoothly to finish the rep."
                )
                feedback_level = "good"

        elif self.phase == "lowering":
            if is_down:
                if self._reached_top and self._can_count_rep(timestamp):
                    self._record_rep(timestamp)
                    rep_completed = True
                    feedback.append(
                        f"Rep {self.reps} counted! Controlled curl completed."
                    )
                    feedback_level = "good"
                elif self._reached_top:
                    feedback.append(
                        "Control the tempo between curls for accurate counting."
                    )
                    feedback_level = "warning"
                self.phase = "down"
                self._reached_top = False
                self._started_curl = False
                self._min_elbow_in_cycle = 180.0
            elif is_up:
                self.phase = "top"
                feedback.append("Now lower your forearms back down.")
            else:
                feedback.append(
                    "Extend your elbows fully at the bottom to finish the rep."
                )

        if swing_angle > max_swing and self.phase in ("curling", "top", "lowering"):
            feedback.append(
                "Approximate posture tip: keep your elbows closer to your "
                "sides to avoid swinging."
            )
            if feedback_level == "info":
                feedback_level = "warning"

        span = max(1.0, down_thr - up_thr)
        progress = max(0.0, min(1.0, (down_thr - elbow_angle) / span))

        return {
            "exercise_key": self.exercise_key,
            "exercise_name": self.exercise_name,
            "reps": self.reps,
            "phase": self.phase,
            "primary_angle": round(elbow_angle, 1),
            "secondary_angle": round(swing_angle, 1),
            "angles": {
                "elbow": round(elbow_angle, 1),
                "upper_arm_swing": round(swing_angle, 1),
            },
            "progress": round(progress, 3),
            "side_used": side_used,
            "landmarks_valid": True,
            "rep_completed": rep_completed,
            "partial_detected": partial_detected,
            "feedback": feedback or ["Tracking biceps curls."],
            "feedback_level": feedback_level,
            "disclaimer": FORM_DISCLAIMER,
        }

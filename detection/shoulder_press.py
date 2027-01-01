
"""Shoulder press detection using shoulder, elbow, and wrist geometry."""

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
    calculate_angle,
)


class ShoulderPressDetector(BaseExercise):
    """Detects shoulder press cycles requiring elbow extension and wrist elevation."""

    exercise_key = "shoulder_press"
    exercise_name = "Shoulder Press"

    def __init__(self, thresholds: Optional[Dict] = None, min_visibility: float = 0.55):
        defaults = {
            "down_elbow_angle": 100.0,
            "up_elbow_angle": 158.0,
            "partial_warning_angle": 128.0,
            "wrist_above_shoulder_margin": 0.04,
            "smoothing_alpha": 0.45,
            "min_phase_frames": 2,
            "min_rep_interval_sec": 0.65,
        }
        if thresholds:
            defaults.update(thresholds)
        super().__init__(defaults, min_visibility=min_visibility)
        self._max_elbow_in_cycle: float = 0.0
        self._reached_top: bool = False
        self._started_press: bool = False

    def reset(self) -> None:
        super().reset()
        self._max_elbow_in_cycle = 0.0
        self._reached_top = False
        self._started_press = False

    def process(self, landmarks: List[Dict], timestamp: Optional[float] = None) -> Dict:
        left_ok = all_visible(
            landmarks, (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST), self.min_visibility
        )
        right_ok = all_visible(
            landmarks, (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST), self.min_visibility
        )

        if not left_ok and not right_ok:
            return self._empty_result(
                (
                    "Shoulders, elbows, or wrists are not clearly visible. "
                    "Leave headroom above your head in the frame."
                )
            )

        margin = float(self.thresholds["wrist_above_shoulder_margin"])

        if left_ok and right_ok:
            l_angle = calculate_angle(
                landmarks[LEFT_SHOULDER], landmarks[LEFT_ELBOW], landmarks[LEFT_WRIST]
            )
            r_angle = calculate_angle(
                landmarks[RIGHT_SHOULDER],
                landmarks[RIGHT_ELBOW],
                landmarks[RIGHT_WRIST],
            )
            raw_elbow = (l_angle + r_angle) / 2.0
            wrist_above_l = landmarks[LEFT_SHOULDER]["y"] - landmarks[LEFT_WRIST]["y"]
            wrist_above_r = landmarks[RIGHT_SHOULDER]["y"] - landmarks[RIGHT_WRIST]["y"]
            raw_elev = (wrist_above_l + wrist_above_r) / 2.0
            side_used = "both"
            symmetry_diff = abs(l_angle - r_angle)
        elif left_ok:
            raw_elbow = calculate_angle(
                landmarks[LEFT_SHOULDER], landmarks[LEFT_ELBOW], landmarks[LEFT_WRIST]
            )
            raw_elev = landmarks[LEFT_SHOULDER]["y"] - landmarks[LEFT_WRIST]["y"]
            side_used = "left"
            symmetry_diff = 0.0
        else:
            raw_elbow = calculate_angle(
                landmarks[RIGHT_SHOULDER],
                landmarks[RIGHT_ELBOW],
                landmarks[RIGHT_WRIST],
            )
            raw_elev = landmarks[RIGHT_SHOULDER]["y"] - landmarks[RIGHT_WRIST]["y"]
            side_used = "right"
            symmetry_diff = 0.0

        elbow_angle = self.smoother.update("elbow", raw_elbow)
        wrist_elevation = self.smoother.update("wrist_elev", raw_elev)

        down_thr = float(self.thresholds["down_elbow_angle"])
        up_thr = float(self.thresholds["up_elbow_angle"])
        partial_thr = float(self.thresholds["partial_warning_angle"])

        # Wrists must be above shoulders in the top position.
        # Smaller y values mean higher positions in the image.
        overhead_ok = wrist_elevation >= margin
        is_down = self._confirm_condition(
            "down", elbow_angle <= down_thr and wrist_elevation >= -0.06
        )
        is_up = self._confirm_condition("up", elbow_angle >= up_thr and overhead_ok)

        feedback: List[str] = []
        feedback_level = "info"
        rep_completed = False
        partial_detected = False

        if self.phase == "ready":
            if is_down:
                self.phase = "down"
                self._max_elbow_in_cycle = elbow_angle
                self._reached_top = False
                self._started_press = False
                feedback.append("Rack position locked. Press smoothly overhead.")
                feedback_level = "good"
            else:
                feedback.append(
                    "Bring hands to shoulder height with elbows bent (~90°) to begin."
                )

        elif self.phase == "down":
            if elbow_angle > down_thr + 10 and wrist_elevation > 0.0:
                self.phase = "pressing"
                self._started_press = True
                self._max_elbow_in_cycle = elbow_angle
                feedback.append("Pressing overhead — keep your core braced.")
            else:
                feedback.append("Ready at shoulder height. Drive straight upward.")
                feedback_level = "good"

        elif self.phase == "pressing":
            self._max_elbow_in_cycle = max(self._max_elbow_in_cycle, elbow_angle)
            if is_up:
                self.phase = "top"
                self._reached_top = True
                feedback.append("Full overhead lockout! Lower back under control.")
                feedback_level = "good"
            elif is_down and self._started_press:
                if self._max_elbow_in_cycle >= partial_thr:
                    partial_detected = True
                    feedback.append(

                            f"Incomplete press "
                            f"(peak elbow ~{round(self._max_elbow_in_cycle)}°). "

                        f"Extend overhead past {int(up_thr)}° to count the rep."
                    )
                    feedback_level = "warning"
                else:
                    feedback.append("Press fully overhead before lowering back down.")
                self.phase = "down"
                self._started_press = False
                self._max_elbow_in_cycle = 0.0
            elif elbow_angle >= up_thr and not overhead_ok:
                feedback.append(
                    "Keep pressing vertically so your wrists rise above your shoulders."
                )
                feedback_level = "warning"
            else:
                feedback.append("Keep pressing straight upward.")

        elif self.phase == "top":
            self._max_elbow_in_cycle = max(self._max_elbow_in_cycle, elbow_angle)
            if elbow_angle < up_thr - 12:
                self.phase = "lowering"
                feedback.append("Lowering back to shoulder level.")
            else:
                feedback.append("Good extension overhead. Lower smoothly.")
                feedback_level = "good"

        elif self.phase == "lowering":
            if is_down:
                if self._reached_top and self._can_count_rep(timestamp):
                    self._record_rep(timestamp)
                    rep_completed = True
                    feedback.append(
                        f"Rep {self.reps} counted! Full shoulder press completed."
                    )
                    feedback_level = "good"
                elif self._reached_top:
                    feedback.append("Pause briefly at the bottom for steady tracking.")
                    feedback_level = "warning"
                self.phase = "down"
                self._reached_top = False
                self._started_press = False
                self._max_elbow_in_cycle = 0.0
            elif is_up:
                self.phase = "top"
                feedback.append("Lower your hands back down to shoulder level.")
            else:
                feedback.append("Keep lowering elbows toward ~90° to finish the rep.")

        if (
            side_used == "both"
            and symmetry_diff > 28
            and self.phase in ("pressing", "top", "lowering")
        ):
            feedback.append(
                (
                    "Approximate posture tip: arms look uneven — "
                    "try pressing both sides at the same pace."
                )
            )
            if feedback_level == "info":
                feedback_level = "warning"

        span = max(1.0, up_thr - down_thr)
        progress = max(0.0, min(1.0, (elbow_angle - down_thr) / span))

        return {
            "exercise_key": self.exercise_key,
            "exercise_name": self.exercise_name,
            "reps": self.reps,
            "phase": self.phase,
            "primary_angle": round(elbow_angle, 1),
            "secondary_angle": round(wrist_elevation * 100.0, 1),
            "angles": {
                "elbow": round(elbow_angle, 1),
                "wrist_elevation": round(wrist_elevation * 100.0, 1),
            },
            "progress": round(progress, 3),
            "side_used": side_used,
            "landmarks_valid": True,
            "rep_completed": rep_completed,
            "partial_detected": partial_detected,
            "feedback": feedback or ["Tracking shoulder press."],
            "feedback_level": feedback_level,
            "disclaimer": FORM_DISCLAIMER,
        }

"""Push-up detection module using shoulder, elbow, wrist, and body-line landmarks."""

from typing import Dict, List, Optional

from detection.base_exercise import (
    FORM_DISCLAIMER,
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    BaseExercise,
    all_visible,
    average_visibility,
    calculate_angle,
)


class PushupDetector(BaseExercise):
    """Detects complete push-up cycles with elbow range and plank alignment checks."""

    exercise_key = "pushups"
    exercise_name = "Push-ups"

    def __init__(self, thresholds: Optional[Dict] = None, min_visibility: float = 0.55):
        defaults = {
            "up_elbow_angle": 158.0,
            "down_elbow_angle": 95.0,
            "partial_warning_angle": 125.0,
            "min_body_line_angle": 145.0,
            "smoothing_alpha": 0.45,
            "min_phase_frames": 2,
            "min_rep_interval_sec": 0.65,
        }
        if thresholds:
            defaults.update(thresholds)
        super().__init__(defaults, min_visibility=min_visibility)
        self._min_elbow_in_cycle: float = 180.0
        self._reached_bottom: bool = False
        self._started_lowering: bool = False

    def reset(self) -> None:
        super().reset()
        self._min_elbow_in_cycle = 180.0
        self._reached_bottom = False
        self._started_lowering = False

    def process(self, landmarks: List[Dict], timestamp: Optional[float] = None) -> Dict:
        left_ok = all_visible(landmarks, (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST), self.min_visibility)
        right_ok = all_visible(landmarks, (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST), self.min_visibility)

        if not left_ok and not right_ok:
            return self._empty_result(
                "Shoulders, elbows, or wrists are not clearly visible. Angle the camera from the side to show your plank."
            )

        if left_ok and right_ok:
            left_elbow = calculate_angle(landmarks[LEFT_SHOULDER], landmarks[LEFT_ELBOW], landmarks[LEFT_WRIST])
            right_elbow = calculate_angle(landmarks[RIGHT_SHOULDER], landmarks[RIGHT_ELBOW], landmarks[RIGHT_WRIST])
            raw_elbow = (left_elbow + right_elbow) / 2.0
            side_used = "both"
        elif left_ok:
            raw_elbow = calculate_angle(landmarks[LEFT_SHOULDER], landmarks[LEFT_ELBOW], landmarks[LEFT_WRIST])
            side_used = "left"
        else:
            raw_elbow = calculate_angle(landmarks[RIGHT_SHOULDER], landmarks[RIGHT_ELBOW], landmarks[RIGHT_WRIST])
            side_used = "right"

        elbow_angle = self.smoother.update("elbow", raw_elbow)

        # Optional body-line angle check (shoulder - hip - ankle)
        body_angle = None
        left_body_ok = all_visible(landmarks, (LEFT_SHOULDER, LEFT_HIP, LEFT_ANKLE), self.min_visibility)
        right_body_ok = all_visible(landmarks, (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_ANKLE), self.min_visibility)
        if left_body_ok and right_body_ok:
            l_vis = average_visibility(landmarks, (LEFT_SHOULDER, LEFT_HIP, LEFT_ANKLE))
            r_vis = average_visibility(landmarks, (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_ANKLE))
            if l_vis >= r_vis:
                body_angle = calculate_angle(landmarks[LEFT_SHOULDER], landmarks[LEFT_HIP], landmarks[LEFT_ANKLE])
            else:
                body_angle = calculate_angle(landmarks[RIGHT_SHOULDER], landmarks[RIGHT_HIP], landmarks[RIGHT_ANKLE])
        elif left_body_ok:
            body_angle = calculate_angle(landmarks[LEFT_SHOULDER], landmarks[LEFT_HIP], landmarks[LEFT_ANKLE])
        elif right_body_ok:
            body_angle = calculate_angle(landmarks[RIGHT_SHOULDER], landmarks[RIGHT_HIP], landmarks[RIGHT_ANKLE])

        if body_angle is not None:
            body_angle = self.smoother.update("body_line", body_angle)

        up_thr = float(self.thresholds["up_elbow_angle"])
        down_thr = float(self.thresholds["down_elbow_angle"])
        partial_thr = float(self.thresholds["partial_warning_angle"])
        min_body_line = float(self.thresholds["min_body_line_angle"])

        is_up = self._confirm_condition("up", elbow_angle >= up_thr)
        is_down = self._confirm_condition("down", elbow_angle <= down_thr)

        feedback: List[str] = []
        feedback_level = "info"
        rep_completed = False
        partial_detected = False

        if self.phase == "ready":
            if is_up:
                self.phase = "up"
                self._min_elbow_in_cycle = 180.0
                self._reached_bottom = False
                self._started_lowering = False
                feedback.append("Top plank position detected. Lower your chest under control.")
                feedback_level = "good"
            else:
                feedback.append("Start in a plank with arms extended to calibrate push-ups.")

        elif self.phase == "up":
            if elbow_angle < up_thr - 12:
                self.phase = "lowering"
                self._started_lowering = True
                self._min_elbow_in_cycle = elbow_angle
                feedback.append("Lowering — keep elbows controlled and core engaged.")
            else:
                feedback.append("Hold steady plank, then lower until elbows reach ~90°.")
                feedback_level = "good"

        elif self.phase == "lowering":
            self._min_elbow_in_cycle = min(self._min_elbow_in_cycle, elbow_angle)
            if is_down:
                self.phase = "bottom"
                self._reached_bottom = True
                feedback.append("Good depth! Press back up to full extension.")
                feedback_level = "good"
            elif is_up and self._started_lowering:
                if self._min_elbow_in_cycle <= partial_thr:
                    partial_detected = True
                    feedback.append(
                        f"Incomplete push-up (lowest elbow ~{round(self._min_elbow_in_cycle)}°). "
                        f"Lower past {int(down_thr)}° for a valid rep."
                    )
                    feedback_level = "warning"
                else:
                    feedback.append("Lower your chest closer to the floor for a complete rep.")
                self.phase = "up"
                self._started_lowering = False
                self._min_elbow_in_cycle = 180.0
            else:
                feedback.append("Keep lowering smoothly until elbows reach ~90-95°.")

        elif self.phase == "bottom":
            self._min_elbow_in_cycle = min(self._min_elbow_in_cycle, elbow_angle)
            if elbow_angle > down_thr + 10:
                self.phase = "pushing"
                feedback.append("Pushing up — drive through your palms.")
            else:
                feedback.append("Bottom reached. Push straight back up.")
                feedback_level = "good"

        elif self.phase == "pushing":
            if is_up:
                if self._reached_bottom and self._can_count_rep(timestamp):
                    self._record_rep(timestamp)
                    rep_completed = True
                    feedback.append(f"Rep {self.reps} counted! Clean push-up cycle.")
                    feedback_level = "good"
                elif self._reached_bottom:
                    feedback.append("Keep a steady tempo for accurate counting.")
                    feedback_level = "warning"
                self.phase = "up"
                self._reached_bottom = False
                self._started_lowering = False
                self._min_elbow_in_cycle = 180.0
            elif is_down:
                self.phase = "bottom"
                feedback.append("Press firmly back to full arm extension.")
            else:
                feedback.append("Finish extending your arms to complete the rep.")

        if body_angle is not None and body_angle < min_body_line:
            feedback.append(
                f"Approximate posture tip: keep your body straighter (hip line ~{round(body_angle)}°); avoid sagging or piking."
            )
            feedback_level = "warning"

        span = max(1.0, up_thr - down_thr)
        progress = max(0.0, min(1.0, (up_thr - elbow_angle) / span))

        return {
            "exercise_key": self.exercise_key,
            "exercise_name": self.exercise_name,
            "reps": self.reps,
            "phase": self.phase,
            "primary_angle": round(elbow_angle, 1),
            "secondary_angle": round(body_angle, 1) if body_angle is not None else None,
            "angles": {
                "elbow": round(elbow_angle, 1),
                "body_line": round(body_angle, 1) if body_angle is not None else None,
            },
            "progress": round(progress, 3),
            "side_used": side_used,
            "landmarks_valid": True,
            "rep_completed": rep_completed,
            "partial_detected": partial_detected,
            "feedback": feedback or ["Tracking push-ups."],
            "feedback_level": feedback_level,
            "disclaimer": FORM_DISCLAIMER,
        }

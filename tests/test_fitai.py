"""Systematic automated tests for FITAI backend, DB, auth, and all 5 exercise detectors."""

import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Use a temp secret & test DB per test case
from app import create_app
from config import Config
from detection.base_exercise import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from detection.biceps_curl import BicepsCurlDetector
from detection.lunges import LungesDetector
from detection.pushup import PushupDetector
from detection.rep_counter import WorkoutTracker
from detection.shoulder_press import ShoulderPressDetector
from detection.squat import SquatDetector


def blank_landmarks(vis: float = 0.98):
    return [{"x": 0.5, "y": 0.5, "z": 0.0, "visibility": vis} for _ in range(33)]


def place_joint_at_angle(origin, parent, length, angle_deg, bend_sign=1.0):
    """Place a child point relative to origin so angle(parent, origin, child) == angle_deg."""
    vx = parent["x"] - origin["x"]
    vy = parent["y"] - origin["y"]
    base_angle = math.atan2(vy, vx)
    target_angle = base_angle + bend_sign * math.radians(angle_deg)
    return {
        "x": origin["x"] + math.cos(target_angle) * length,
        "y": origin["y"] + math.sin(target_angle) * length,
        "z": 0.0,
        "visibility": 0.98,
    }


def make_squat_landmarks(knee_angle_deg: float):
    lm = blank_landmarks()
    for hip_i, knee_i, ankle_i, sh_i, x_off in (
        (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE, LEFT_SHOULDER, -0.06),
        (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE, RIGHT_SHOULDER, 0.06),
    ):
        knee = {"x": 0.5 + x_off, "y": 0.65, "z": 0.0, "visibility": 0.98}
        hip = {"x": 0.45 + x_off, "y": 0.45, "z": 0.0, "visibility": 0.98}
        ankle = place_joint_at_angle(knee, hip, 0.22, knee_angle_deg, bend_sign=-1.0)
        sh = {"x": 0.46 + x_off, "y": 0.23, "z": 0.0, "visibility": 0.98}
        lm[sh_i], lm[hip_i], lm[knee_i], lm[ankle_i] = sh, hip, knee, ankle
    return lm


def make_pushup_landmarks(elbow_angle_deg: float, body_straight: bool = True):
    lm = blank_landmarks()
    for sh_i, el_i, wr_i, hip_i, ank_i in (
        (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, LEFT_HIP, LEFT_ANKLE),
        (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, RIGHT_HIP, RIGHT_ANKLE),
    ):
        elbow = {"x": 0.6, "y": 0.62, "z": 0.0, "visibility": 0.98}
        sh = {"x": 0.62, "y": 0.42, "z": 0.0, "visibility": 0.98}
        wrist = place_joint_at_angle(elbow, sh, 0.18, elbow_angle_deg, bend_sign=1.0)
        hip = {"x": 0.40, "y": 0.46 if body_straight else 0.65, "z": 0.0, "visibility": 0.98}
        ankle = {"x": 0.18, "y": 0.50, "z": 0.0, "visibility": 0.98}
        lm[sh_i], lm[el_i], lm[wr_i], lm[hip_i], lm[ank_i] = sh, elbow, wrist, hip, ankle
    return lm


def make_curl_landmarks(elbow_angle_deg: float):
    lm = blank_landmarks()
    for sh_i, el_i, wr_i, x_off in (
        (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, -0.08),
        (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, 0.08),
    ):
        sh = {"x": 0.5 + x_off, "y": 0.25, "z": 0.0, "visibility": 0.98}
        el = {"x": 0.5 + x_off, "y": 0.47, "z": 0.0, "visibility": 0.98}
        wr = place_joint_at_angle(el, sh, 0.20, elbow_angle_deg, bend_sign=1.0)
        lm[sh_i], lm[el_i], lm[wr_i] = sh, el, wr
    return lm


def make_press_landmarks(elbow_angle_deg: float, overhead: bool = True):
    lm = blank_landmarks()
    for sh_i, el_i, wr_i, x_off, sign in (
        (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST, -0.09, -1.0),
        (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST, 0.09, 1.0),
    ):
        sh = {"x": 0.5 + x_off, "y": 0.45, "z": 0.0, "visibility": 0.98}
        # Elbow slightly below/beside shoulder at bottom, elevated near top
        el_y = 0.34 if overhead and elbow_angle_deg > 130 else 0.48
        el = {"x": 0.5 + x_off * 1.6, "y": el_y, "z": 0.0, "visibility": 0.98}
        wr = place_joint_at_angle(el, sh, 0.20, elbow_angle_deg, bend_sign=sign)
        if not overhead:
            wr["y"] = sh["y"] + 0.05  # below shoulder to simulate wrong press plane
        lm[sh_i], lm[el_i], lm[wr_i] = sh, el, wr
    return lm


def make_lunge_landmarks(left_knee_deg: float, right_knee_deg: float, stride_sep: float = 0.25):
    lm = blank_landmarks()
    # Left leg
    l_hip = {"x": 0.5 - stride_sep * 0.45, "y": 0.44, "z": 0.0, "visibility": 0.98}
    l_sh = {"x": l_hip["x"], "y": 0.20, "z": 0.0, "visibility": 0.98}
    l_knee = {"x": l_hip["x"] - 0.04, "y": 0.64, "z": 0.0, "visibility": 0.98}
    l_ankle = place_joint_at_angle(l_knee, l_hip, 0.22, left_knee_deg, bend_sign=1.0)
    # Right leg (placed separately without mutating ankle angle afterwards)
    r_hip = {"x": 0.5 + stride_sep * 0.65, "y": 0.44, "z": 0.0, "visibility": 0.98}
    r_sh = {"x": r_hip["x"], "y": 0.20, "z": 0.0, "visibility": 0.98}
    r_knee = {"x": r_hip["x"] + 0.04, "y": 0.64, "z": 0.0, "visibility": 0.98}
    r_ankle = place_joint_at_angle(r_knee, r_hip, 0.22, right_knee_deg, bend_sign=-1.0)
    lm[LEFT_SHOULDER], lm[LEFT_HIP], lm[LEFT_KNEE], lm[LEFT_ANKLE] = l_sh, l_hip, l_knee, l_ankle
    lm[RIGHT_SHOULDER], lm[RIGHT_HIP], lm[RIGHT_KNEE], lm[RIGHT_ANKLE] = r_sh, r_hip, r_knee, r_ankle
    return lm


def run_sequence(detector, sequence, start_t=10.0):
    t = start_t
    last = None
    rep_events = 0
    partial_events = 0
    for lms in sequence:
        res = detector.process(lms, timestamp=t)
        if res["rep_completed"]:
            rep_events += 1
        if res["partial_detected"]:
            partial_events += 1
        last = res
        t += 0.2
    return last, rep_events, partial_events


class TestExerciseDetectors(unittest.TestCase):
    def test_squat_full_cycle_and_partial_rejection(self):
        det = SquatDetector(Config.EXERCISE_THRESHOLDS["squats"])
        # Full squat
        full_seq = (
            [make_squat_landmarks(172)] * 4
            + [make_squat_landmarks(140)] * 2
            + [make_squat_landmarks(110)] * 2
            + [make_squat_landmarks(90)] * 5
            + [make_squat_landmarks(125)] * 2
            + [make_squat_landmarks(170)] * 5
        )
        res, reps, _ = run_sequence(det, full_seq)
        self.assertEqual(reps, 1)
        self.assertEqual(res["reps"], 1)

        # Partial squat should NOT count
        partial_seq = (
            [make_squat_landmarks(172)] * 3
            + [make_squat_landmarks(122)] * 4
            + [make_squat_landmarks(170)] * 4
        )
        res2, reps2, partials = run_sequence(det, partial_seq)
        self.assertEqual(reps2, 0)
        self.assertEqual(res2["reps"], 1)
        self.assertGreaterEqual(partials, 1)

        # Missing landmarks should NOT count
        low_vis = blank_landmarks(vis=0.1)
        out = det.process(low_vis, timestamp=30.0)
        self.assertFalse(out["landmarks_valid"])
        self.assertFalse(out["rep_completed"])

    def test_pushup_full_cycle_and_alignment_warning(self):
        det = PushupDetector(Config.EXERCISE_THRESHOLDS["pushups"])
        seq = (
            [make_pushup_landmarks(170)] * 4
            + [make_pushup_landmarks(130)] * 2
            + [make_pushup_landmarks(88)] * 5
            + [make_pushup_landmarks(130)] * 2
            + [make_pushup_landmarks(168)] * 5
        )
        res, reps, _ = run_sequence(det, seq)
        self.assertEqual(reps, 1)
        self.assertEqual(res["reps"], 1)

        # Sagging hips feedback check
        sag = det.process(make_pushup_landmarks(165, body_straight=False), timestamp=20.0)
        self.assertTrue(any("straighter" in f.lower() for f in sag["feedback"]))

    def test_biceps_curl_full_cycle_and_partial(self):
        det = BicepsCurlDetector(Config.EXERCISE_THRESHOLDS["biceps_curls"])
        full = (
            [make_curl_landmarks(165)] * 4
            + [make_curl_landmarks(110)] * 2
            + [make_curl_landmarks(45)] * 5
            + [make_curl_landmarks(110)] * 2
            + [make_curl_landmarks(162)] * 5
        )
        res, reps, _ = run_sequence(det, full)
        self.assertEqual(reps, 1)
        self.assertEqual(res["reps"], 1)

        partial = (
            [make_curl_landmarks(165)] * 3
            + [make_curl_landmarks(85)] * 4
            + [make_curl_landmarks(165)] * 4
        )
        _, reps2, partials = run_sequence(det, partial)
        self.assertEqual(reps2, 0)
        self.assertGreaterEqual(partials, 1)

    def test_shoulder_press_full_cycle_and_overhead_gate(self):
        det = ShoulderPressDetector(Config.EXERCISE_THRESHOLDS["shoulder_press"])
        full = (
            [make_press_landmarks(90, overhead=True)] * 4
            + [make_press_landmarks(130, overhead=True)] * 2
            + [make_press_landmarks(170, overhead=True)] * 5
            + [make_press_landmarks(125, overhead=True)] * 2
            + [make_press_landmarks(90, overhead=True)] * 5
        )
        res, reps, _ = run_sequence(det, full)
        self.assertEqual(reps, 1)
        self.assertEqual(res["reps"], 1)

        # Wrists below shoulders must NOT count
        not_overhead = (
            [make_press_landmarks(90, overhead=True)] * 3
            + [make_press_landmarks(170, overhead=False)] * 5
            + [make_press_landmarks(90, overhead=True)] * 4
        )
        _, reps2, _ = run_sequence(det, not_overhead)
        self.assertEqual(reps2, 0)

    def test_lunges_left_and_right_reps(self):
        det = LungesDetector(Config.EXERCISE_THRESHOLDS["lunges"])
        # Left lead lunge
        left_seq = (
            [make_lunge_landmarks(172, 172, 0.25)] * 4
            + [make_lunge_landmarks(130, 140, 0.28)] * 2
            + [make_lunge_landmarks(92, 106, 0.30)] * 5
            + [make_lunge_landmarks(135, 140, 0.25)] * 2
            + [make_lunge_landmarks(172, 172, 0.25)] * 5
        )
        res1, reps1, _ = run_sequence(det, left_seq)
        self.assertEqual(reps1, 1)
        self.assertEqual(res1["angles"]["left_reps"], 1)

        # Right lead lunge
        right_seq = (
            [make_lunge_landmarks(172, 172, 0.25)] * 3
            + [make_lunge_landmarks(140, 130, 0.28)] * 2
            + [make_lunge_landmarks(106, 92, 0.30)] * 5
            + [make_lunge_landmarks(140, 135, 0.25)] * 2
            + [make_lunge_landmarks(172, 172, 0.25)] * 5
        )
        res2, reps2, _ = run_sequence(det, right_seq, start_t=25.0)
        self.assertEqual(reps2, 1)
        self.assertEqual(res2["angles"]["right_reps"], 1)
        self.assertEqual(res2["reps"], 2)

    def test_tracker_sets_pause_resume_and_rest(self):
        tracker = WorkoutTracker(
            exercise_key="squats",
            target_reps=1,
            target_sets=2,
            rest_seconds=10,
            thresholds_map=Config.EXERCISE_THRESHOLDS,
        )
        # Idle ignores reps
        tracker.process_landmarks(make_squat_landmarks(172))
        self.assertEqual(tracker.total_reps, 0)

        tracker.start()
        self.assertEqual(tracker.status, "active")

        # Pause ignores reps
        tracker.pause()
        self.assertEqual(tracker.status, "paused")
        tracker.process_landmarks(make_squat_landmarks(90))
        self.assertEqual(tracker.total_reps, 0)

        tracker.resume()
        self.assertEqual(tracker.status, "active")


class TestFlaskAppFlows(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        class TestConfig(Config):
            TESTING = True
            DATABASE_PATH = str(Path(self.tmpdir.name) / "test_fitai.db")
            SECRET_KEY = "test-secret-key-for-unit-tests-only"

        self.app = create_app(TestConfig)
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_end_to_end_user_journey(self):
        # Landing page renders
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"FIT", r.data)

        # Protected page redirects to login
        r = self.client.get("/dashboard")
        self.assertEqual(r.status_code, 302)
        self.assertIn("/login", r.headers["Location"])

        # Protected API returns 401
        r = self.client.get("/api/dashboard/stats")
        self.assertEqual(r.status_code, 401)

        # Register new user
        r = self.client.post("/register", data={
            "name": "Alex Rivera",
            "email": "alex@example.com",
            "username": "alex_fit",
            "password": "password123",
            "confirm_password": "password123",
        }, follow_redirects=True)
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Start Your First FITAI Session", r.data)  # Real empty state!

        # Verify password is NOT stored in plain text
        with self.app.app_context():
            from database.db import get_db
            row = get_db().execute("SELECT password_hash FROM users WHERE username = 'alex_fit'").fetchone()
            self.assertIsNotNone(row)
            self.assertNotEqual(row["password_hash"], "password123")
            self.assertTrue(len(row["password_hash"]) > 20)

        # All 5 exercises listed on /workout
        r = self.client.get("/workout")
        self.assertEqual(r.status_code, 200)
        for name in (b"Squats", b"Push-ups", b"Biceps Curls", b"Shoulder Press", b"Lunges"):
            self.assertIn(name, r.data)

        # Save a real workout via API
        r = self.client.post("/api/workout/save", json={
            "exercise_key": "squats",
            "total_reps": 30,
            "total_sets": 3,
            "target_reps": 10,
            "target_sets": 3,
            "duration": 185,
            "notes": "Controlled depth test",
        })
        self.assertEqual(r.status_code, 200)
        saved_id = r.get_json()["session"]["id"]

        # Dashboard stats reflect saved DB row
        stats = self.client.get("/api/dashboard/stats").get_json()["data"]
        self.assertTrue(stats["has_data"])
        self.assertEqual(stats["summary"]["total_workouts"], 1)
        self.assertEqual(stats["summary"]["total_reps"], 30)
        self.assertEqual(stats["distribution"][0]["exercise_name"], "Squats")

        # History shows saved record
        r = self.client.get("/history")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Squats", r.data)
        self.assertIn(b"Controlled depth test", r.data)

        # Profile update & logout
        r = self.client.post("/api/profile/update", json={"name": "Alex R."})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["name"], "Alex R.")

        # Delete history row
        r = self.client.delete(f"/api/history/{saved_id}")
        self.assertEqual(r.status_code, 200)
        stats_after = self.client.get("/api/dashboard/stats").get_json()["data"]
        self.assertEqual(stats_after["summary"]["total_workouts"], 0)

        # Duplicate registration blocked
        self.client.post("/logout")
        r = self.client.post("/register", data={
            "name": "Clone",
            "email": "alex@example.com",
            "username": "alex_clone",
            "password": "password123",
            "confirm_password": "password123",
        })
        self.assertEqual(r.status_code, 409)

        # Wrong password rejected
        r = self.client.post("/login", data={"identifier": "alex_fit", "password": "wrong"})
        self.assertEqual(r.status_code, 401)

        # Login with username succeeds
        r = self.client.post("/login", data={"identifier": "alex_fit", "password": "password123"}, follow_redirects=False)
        self.assertEqual(r.status_code, 302)
        self.assertIn("/dashboard", r.headers["Location"])

        # Live workout page renders cleanly
        r = self.client.get("/workout/live?exercise=lunges")
        self.assertEqual(r.status_code, 200)
        self.assertIn(b"Lunges", r.data)

        # Invalid image payload handled gracefully
        r = self.client.post("/api/workout/analyze", json={"image": ""})
        self.assertEqual(r.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)

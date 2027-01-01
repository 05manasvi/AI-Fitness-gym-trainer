"""Workout selection, live AI pose tracking APIs, saving, and history routes."""

import base64
import sqlite3
import threading
from datetime import datetime
from typing import Dict, Optional

import numpy as np
from flask import Blueprint, current_app, jsonify, render_template, request

from database.db import get_db
from detection.pose_detector import POSE_CONNECTIONS, PoseDetector
from detection.rep_counter import (
    EXERCISE_CATALOG,
    EXERCISE_MAP,
    WorkoutTracker,
    get_exercise_info,
)
from routes.auth import api_login_required, get_current_user, login_required
from routes.dashboard import format_duration

workout_bp = Blueprint("workout", __name__)

_tracker_lock = threading.Lock()
_user_trackers: Dict[int, WorkoutTracker] = {}

_detector_lock = threading.Lock()
_pose_detector: Optional[PoseDetector] = None


def get_pose_detector() -> PoseDetector:
    """Lazy-initialize and reuse the shared MediaPipe PoseDetector."""
    global _pose_detector
    with _detector_lock:
        if _pose_detector is None:
            _pose_detector = PoseDetector(
                model_path=current_app.config["POSE_MODEL_PATH"],
                min_detection_confidence=current_app.config[
                    "MIN_POSE_DETECTION_CONFIDENCE"
                ],
                min_presence_confidence=current_app.config[
                    "MIN_POSE_PRESENCE_CONFIDENCE"
                ],
                min_tracking_confidence=current_app.config["MIN_TRACKING_CONFIDENCE"],
            )
        return _pose_detector


def _create_tracker(
    user_id: int,
    exercise_key: str,
    target_reps: int,
    target_sets: int,
    rest_seconds: int,
) -> WorkoutTracker:
    tracker = WorkoutTracker(
        exercise_key=exercise_key,
        target_reps=target_reps,
        target_sets=target_sets,
        rest_seconds=rest_seconds,
        thresholds_map=current_app.config["EXERCISE_THRESHOLDS"],
        min_visibility=current_app.config["MIN_LANDMARK_VISIBILITY"],
    )
    with _tracker_lock:
        _user_trackers[user_id] = tracker
    return tracker


def get_user_tracker(user_id: int) -> Optional[WorkoutTracker]:
    with _tracker_lock:
        return _user_trackers.get(user_id)


def clear_user_tracker(user_id: int) -> None:
    with _tracker_lock:
        _user_trackers.pop(user_id, None)


def _decode_base64_frame(image_data: str) -> Optional[np.ndarray]:
    """Decode a data URL or raw base64 image string into an OpenCV BGR ndarray."""
    import cv2

    if not image_data or not isinstance(image_data, str):
        return None
    if "," in image_data:
        image_data = image_data.split(",", 1)[1]
    try:
        raw_bytes = base64.b64decode(image_data, validate=False)
    except Exception:
        return None
    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame


@workout_bp.route("/workout")
@login_required
def workout_catalog_page():
    return render_template("workout.html", exercises=EXERCISE_CATALOG)


@workout_bp.route("/workout/live")
@login_required
def live_workout_page():
    selected_key = (request.args.get("exercise") or "squats").strip().lower()
    if selected_key not in EXERCISE_MAP:
        selected_key = "squats"
    selected_exercise = get_exercise_info(selected_key)
    detector_status = get_pose_detector().get_status()
    return render_template(
        "live_workout.html",
        exercise=selected_exercise,
        exercises=EXERCISE_CATALOG,
        default_reps=current_app.config["DEFAULT_TARGET_REPS"],
        default_sets=current_app.config["DEFAULT_TARGET_SETS"],
        default_rest=current_app.config["DEFAULT_REST_SECONDS"],
        detector_status=detector_status,
    )


@workout_bp.route("/history")
@login_required
def history_page():
    user = get_current_user()
    exercise_filter = (request.args.get("exercise") or "").strip().lower()
    status_filter = (request.args.get("status") or "").strip().lower()

    query = """
        SELECT id, exercise_key, exercise_name, total_reps, total_sets,
               target_reps, target_sets, duration, completed_at, status, notes
        FROM workout_sessions
        WHERE user_id = ?
    """
    params = [user["id"]]

    if exercise_filter and exercise_filter in EXERCISE_MAP:
        query += " AND exercise_key = ?"
        params.append(exercise_filter)
    if status_filter in ("completed", "partial", "cancelled"):
        query += " AND status = ?"
        params.append(status_filter)

    query += " ORDER BY datetime(completed_at) DESC, id DESC"

    db = get_db()
    rows = db.execute(query, params).fetchall()
    sessions_list = [
        {
            "id": row["id"],
            "exercise_key": row["exercise_key"],
            "exercise_name": row["exercise_name"],
            "total_reps": row["total_reps"],
            "total_sets": row["total_sets"],
            "target_reps": row["target_reps"],
            "target_sets": row["target_sets"],
            "duration": row["duration"],
            "duration_formatted": format_duration(row["duration"]),
            "completed_at": row["completed_at"],
            "status": row["status"],
            "notes": row["notes"] or "",
        }
        for row in rows
    ]

    summary = {
        "count": len(sessions_list),
        "reps": sum(s["total_reps"] for s in sessions_list),
        "duration_formatted": format_duration(
            sum(s["duration"] for s in sessions_list)
        ),
    }

    return render_template(
        "history.html",
        sessions=sessions_list,
        summary=summary,
        exercises=EXERCISE_CATALOG,
        exercise_filter=exercise_filter,
        status_filter=status_filter,
    )


@workout_bp.route("/api/ai/status")
@api_login_required
def ai_status_api():
    detector = get_pose_detector()
    return jsonify(
        {"ok": True, "detector": detector.get_status(), "connections": POSE_CONNECTIONS}
    )


@workout_bp.route("/api/exercises")
@api_login_required
def exercises_api():
    return jsonify({"ok": True, "exercises": EXERCISE_CATALOG})


@workout_bp.route("/api/workout/session/init", methods=["POST"])
@api_login_required
def init_session_api():
    user = get_current_user()
    data = request.get_json(silent=True) or {}
    exercise_key = str(data.get("exercise_key") or "squats").strip().lower()
    if exercise_key not in EXERCISE_MAP:
        return jsonify(
            {"ok": False, "error": f"Unknown exercise '{exercise_key}'."}
        ), 400

    try:
        target_reps = int(
            data.get("target_reps", current_app.config["DEFAULT_TARGET_REPS"])
        )
        target_sets = int(
            data.get("target_sets", current_app.config["DEFAULT_TARGET_SETS"])
        )
        rest_seconds = int(
            data.get("rest_seconds", current_app.config["DEFAULT_REST_SECONDS"])
        )
    except (ValueError, TypeError):
        return jsonify(
            {
                "ok": False,
                "error": "Target reps, sets, and rest duration must be numbers.",
            }
        ), 400

    tracker = _create_tracker(
        user["id"], exercise_key, target_reps, target_sets, rest_seconds
    )
    return jsonify(
        {
            "ok": True,
            "state": tracker.get_state(),
            "detector": get_pose_detector().get_status(),
        }
    )


@workout_bp.route("/api/workout/session/control", methods=["POST"])
@api_login_required
def control_session_api():
    user = get_current_user()
    data = request.get_json(silent=True) or {}
    action = str(data.get("action") or "").strip().lower()

    tracker = get_user_tracker(user["id"])
    if tracker is None:
        exercise_key = str(data.get("exercise_key") or "squats").strip().lower()
        if exercise_key not in EXERCISE_MAP:
            return jsonify(
                {"ok": False, "error": "No active workout session to control."}
            ), 400
        tracker = _create_tracker(
            user["id"],
            exercise_key,
            int(data.get("target_reps", current_app.config["DEFAULT_TARGET_REPS"])),
            int(data.get("target_sets", current_app.config["DEFAULT_TARGET_SETS"])),
            int(data.get("rest_seconds", current_app.config["DEFAULT_REST_SECONDS"])),
        )

    if action == "start":
        # Allow updating targets cleanly before starting from idle
        if tracker.status == "idle":
            try:
                if "target_reps" in data:
                    tracker.target_reps = max(1, min(200, int(data["target_reps"])))
                if "target_sets" in data:
                    tracker.target_sets = max(1, min(20, int(data["target_sets"])))
                if "rest_seconds" in data:
                    tracker.rest_seconds = max(0, min(300, int(data["rest_seconds"])))
            except (ValueError, TypeError):
                return jsonify(
                    {"ok": False, "error": "Invalid target configuration."}
                ), 400
        state = tracker.start()
    elif action == "pause":
        state = tracker.pause()
    elif action == "resume":
        state = tracker.resume()
    elif action == "skip_rest":
        state = tracker.skip_rest()
    elif action == "reset":
        state = tracker.reset()
    elif action == "finish":
        state = tracker.finish()
    else:
        return jsonify({"ok": False, "error": f"Unsupported action '{action}'."}), 400

    return jsonify({"ok": True, "state": state})


@workout_bp.route("/api/workout/analyze", methods=["POST"])
@api_login_required
def analyze_frame_api():
    user = get_current_user()
    data = request.get_json(silent=True) or {}
    image_data = data.get("image")
    exercise_key = str(data.get("exercise_key") or "").strip().lower()

    if not image_data:
        return jsonify({"ok": False, "error": "Missing webcam frame image data."}), 400

    try:
        frame = _decode_base64_frame(image_data)
    except ImportError:
        return jsonify(
            {
                "ok": False,
                "error": (
                    "OpenCV (opencv-python) is not installed on the server. "
                    "Run: pip install -r requirements.txt"
                ),
            }
        ), 500

    if frame is None:
        return jsonify(
            {"ok": False, "error": "Could not decode webcam frame image."}
        ), 400

    detector = get_pose_detector()
    detection = detector.detect(frame)

    if not detection["ok"]:
        return jsonify(
            {
                "ok": False,
                "pose_detected": False,
                "landmarks": [],
                "connections": POSE_CONNECTIONS,
                "error": detection["error"],
                "detector": detector.get_status(),
            }
        ), 503

    tracker = get_user_tracker(user["id"])
    if tracker is None or (
        exercise_key
        and exercise_key in EXERCISE_MAP
        and tracker.exercise_key != exercise_key
    ):
        target_key = exercise_key if exercise_key in EXERCISE_MAP else "squats"
        tracker = _create_tracker(
            user["id"],
            target_key,
            int(data.get("target_reps", current_app.config["DEFAULT_TARGET_REPS"])),
            int(data.get("target_sets", current_app.config["DEFAULT_TARGET_SETS"])),
            int(data.get("rest_seconds", current_app.config["DEFAULT_REST_SECONDS"])),
        )

    if not detection["pose_detected"]:
        state = tracker.get_state()
        return jsonify(
            {
                "ok": True,
                "pose_detected": False,
                "landmarks": [],
                "connections": POSE_CONNECTIONS,
                "state": state,
                "tracking": {
                    "phase": state["workout_status"],
                    "primary_angle": None,
                    "secondary_angle": None,
                    "angles": {},
                    "progress": 0.0,
                    "landmarks_valid": False,
                    "rep_completed": False,
                    "partial_detected": False,
                    "feedback": [
                        (
                            "No body landmarks detected. Ensure good lighting and "
                            "step back so your body fits in frame."
                        )
                    ],
                    "feedback_level": "warning",
                },
            }
        )

    tracking = tracker.process_landmarks(detection["landmarks"])
    return jsonify(
        {
            "ok": True,
            "pose_detected": True,
            "landmarks": detection["landmarks"],
            "connections": POSE_CONNECTIONS,
            "state": tracker.get_state(),
            "tracking": tracking,
        }
    )


@workout_bp.route("/api/workout/save", methods=["POST"])
@api_login_required
def save_workout_api():
    user = get_current_user()
    data = request.get_json(silent=True) or {}
    tracker = get_user_tracker(user["id"])

    if tracker is not None:
        if tracker.status in ("active", "resting", "paused"):
            tracker.finish()
        exercise_key = tracker.exercise_key
        exercise_name = tracker.exercise_name
        total_reps = tracker.total_reps
        total_sets = tracker.completed_sets
        if total_reps > 0 and total_sets == 0:
            total_sets = 1
        target_reps = tracker.target_reps
        target_sets = tracker.target_sets
        duration = tracker.get_duration_seconds()
    else:
        exercise_key = str(data.get("exercise_key") or "").strip().lower()
        info = get_exercise_info(exercise_key)
        if info is None:
            return jsonify({"ok": False, "error": "Invalid exercise selected."}), 400
        exercise_name = info["name"]
        try:
            total_reps = max(0, int(data.get("total_reps", 0)))
            total_sets = max(0, int(data.get("total_sets", 0)))
            target_reps = max(
                1,
                int(data.get("target_reps", current_app.config["DEFAULT_TARGET_REPS"])),
            )
            target_sets = max(
                1,
                int(data.get("target_sets", current_app.config["DEFAULT_TARGET_SETS"])),
            )
            duration = max(0, int(data.get("duration", 0)))
        except (ValueError, TypeError):
            return jsonify(
                {"ok": False, "error": "Invalid numeric workout values."}
            ), 400

    notes = str(data.get("notes") or "").strip()[:300]

    # Do not accidentally pollute history with completely empty sessions
    if total_reps == 0 and duration < 3:
        return jsonify(
            {
                "ok": False,
                "error": (
                    "No repetitions or active workout time were recorded yet. "
                    "Complete at least 1 rep before saving."
                ),
            }
        ), 400

    target_total_reps = target_reps * target_sets
    if total_sets >= target_sets and total_reps >= target_total_reps:
        status = "completed"
    elif total_reps > 0:
        status = "partial"
    else:
        status = "cancelled"

    completed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        db = get_db()
        cursor = db.execute(
            """
            INSERT INTO workout_sessions (
                user_id, exercise_key, exercise_name,
                total_reps, total_sets, target_reps, target_sets,
                duration, completed_at, status, notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user["id"],
                exercise_key,
                exercise_name,
                total_reps,
                total_sets,
                target_reps,
                target_sets,
                duration,
                completed_at,
                status,
                notes,
            ),
        )
        db.commit()
        session_id = cursor.lastrowid
    except sqlite3.Error as exc:
        return jsonify(
            {"ok": False, "error": f"Database error saving workout: {exc}"}
        ), 500

    clear_user_tracker(user["id"])

    return jsonify(
        {
            "ok": True,
            "message": (
                f"Workout saved! {exercise_name}: "
                f"{total_reps} reps across {total_sets} set(s)."
            ),
            "session": {
                "id": session_id,
                "exercise_key": exercise_key,
                "exercise_name": exercise_name,
                "total_reps": total_reps,
                "total_sets": total_sets,
                "duration": duration,
                "duration_formatted": format_duration(duration),
                "completed_at": completed_at,
                "status": status,
            },
        }
    )


@workout_bp.route("/api/history")
@api_login_required
def history_api():
    user = get_current_user()
    exercise_filter = (request.args.get("exercise") or "").strip().lower()
    query = """
        SELECT id, exercise_key, exercise_name, total_reps, total_sets,
               target_reps, target_sets, duration, completed_at, status, notes
        FROM workout_sessions
        WHERE user_id = ?
    """
    params = [user["id"]]
    if exercise_filter and exercise_filter in EXERCISE_MAP:
        query += " AND exercise_key = ?"
        params.append(exercise_filter)
    query += " ORDER BY datetime(completed_at) DESC, id DESC"

    try:
        db = get_db()
        rows = db.execute(query, params).fetchall()
        data = [
            {
                "id": r["id"],
                "exercise_key": r["exercise_key"],
                "exercise_name": r["exercise_name"],
                "total_reps": r["total_reps"],
                "total_sets": r["total_sets"],
                "target_reps": r["target_reps"],
                "target_sets": r["target_sets"],
                "duration": r["duration"],
                "duration_formatted": format_duration(r["duration"]),
                "completed_at": r["completed_at"],
                "status": r["status"],
                "notes": r["notes"] or "",
            }
            for r in rows
        ]
        return jsonify({"ok": True, "sessions": data})
    except sqlite3.Error as exc:
        return jsonify(
            {"ok": False, "error": f"Database error loading history: {exc}"}
        ), 500


@workout_bp.route("/api/history/<int:session_id>", methods=["DELETE"])
@api_login_required
def delete_history_api(session_id: int):
    user = get_current_user()
    try:
        db = get_db()
        cursor = db.execute(
            "DELETE FROM workout_sessions WHERE id = ? AND user_id = ?",
            (session_id, user["id"]),
        )
        db.commit()
        if cursor.rowcount == 0:
            return jsonify({"ok": False, "error": "Workout record not found."}), 404
        return jsonify({"ok": True, "message": "Workout session deleted."})
    except sqlite3.Error as exc:
        return jsonify(
            {"ok": False, "error": f"Database error deleting record: {exc}"}
        ), 500

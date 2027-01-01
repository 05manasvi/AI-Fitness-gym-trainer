"""User profile page and account management routes."""

import sqlite3

from flask import Blueprint, jsonify, render_template, request, session
from werkzeug.security import check_password_hash, generate_password_hash

from database.db import get_db
from routes.auth import api_login_required, get_current_user, login_required
from routes.dashboard import format_duration

profile_bp = Blueprint("profile", __name__)


@profile_bp.route("/profile")
@login_required
def profile_page():
    user = get_current_user()
    db = get_db()

    totals = db.execute(
        """
        SELECT
            COUNT(*) AS total_workouts,
            COALESCE(SUM(total_reps), 0) AS total_reps,
            COALESCE(SUM(total_sets), 0) AS total_sets,
            COALESCE(SUM(duration), 0) AS total_duration,
            COALESCE(MAX(total_reps), 0) AS best_session_reps
        FROM workout_sessions
        WHERE user_id = ?
        """,
        (user["id"],),
    ).fetchone()

    fav = db.execute(
        """
        SELECT exercise_name, COUNT(*) AS cnt
        FROM workout_sessions
        WHERE user_id = ?
        GROUP BY exercise_key, exercise_name
        ORDER BY cnt DESC, SUM(total_reps) DESC
        LIMIT 1
        """,
        (user["id"],),
    ).fetchone()

    stats = {
        "total_workouts": int(totals["total_workouts"] or 0),
        "total_reps": int(totals["total_reps"] or 0),
        "total_sets": int(totals["total_sets"] or 0),
        "total_duration_formatted": format_duration(int(totals["total_duration"] or 0)),
        "best_session_reps": int(totals["best_session_reps"] or 0),
        "favorite_exercise": fav["exercise_name"] if fav else "None yet",
    }

    return render_template("profile.html", profile_user=user, stats=stats)


@profile_bp.route("/api/profile/update", methods=["POST"])
@api_login_required
def update_profile_api():
    user = get_current_user()
    data = request.get_json(silent=True) or {}
    new_name = str(data.get("name") or "").strip()

    if len(new_name) < 2 or len(new_name) > 80:
        return jsonify(
            {"ok": False, "error": "Name must be between 2 and 80 characters."}
        ), 400

    try:
        db = get_db()
        db.execute("UPDATE users SET name = ? WHERE id = ?", (new_name, user["id"]))
        db.commit()
        session["user_name"] = new_name
        return jsonify(
            {"ok": True, "name": new_name, "message": "Profile updated successfully."}
        )
    except sqlite3.Error as exc:
        return jsonify(
            {"ok": False, "error": f"Database error updating profile: {exc}"}
        ), 500


@profile_bp.route("/api/profile/password", methods=["POST"])
@api_login_required
def change_password_api():
    user = get_current_user()
    data = request.get_json(silent=True) or {}
    current_password = str(data.get("current_password") or "")
    new_password = str(data.get("new_password") or "")
    confirm_password = str(data.get("confirm_password") or "")

    if not current_password or not new_password:
        return jsonify(
            {"ok": False, "error": "Please fill in all password fields."}
        ), 400
    if len(new_password) < 6:
        return jsonify(
            {"ok": False, "error": "New password must be at least 6 characters long."}
        ), 400
    if new_password != confirm_password:
        return jsonify(
            {"ok": False, "error": "New password and confirmation do not match."}
        ), 400

    try:
        db = get_db()
        row = db.execute(
            "SELECT password_hash FROM users WHERE id = ?", (user["id"],)
        ).fetchone()
        if row is None or not check_password_hash(
            row["password_hash"], current_password
        ):
            return jsonify(
                {"ok": False, "error": "Current password is incorrect."}
            ), 403

        db.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (generate_password_hash(new_password), user["id"]),
        )
        db.commit()
        return jsonify({"ok": True, "message": "Password changed successfully."})
    except sqlite3.Error as exc:
        return jsonify(
            {"ok": False, "error": f"Database error changing password: {exc}"}
        ), 500

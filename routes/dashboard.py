"""Dashboard page and real SQLite analytics API routes."""

import sqlite3
from datetime import date, timedelta

from flask import Blueprint, jsonify, render_template

from database.db import get_db
from detection.rep_counter import EXERCISE_CATALOG
from routes.auth import api_login_required, get_current_user, login_required

dashboard_bp = Blueprint("dashboard", __name__)


def format_duration(seconds: int) -> str:
    """Format duration in seconds into a readable H:MM:SS or MM:SS or Xm string."""
    total = max(0, int(seconds or 0))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes}m"
    if minutes > 0:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def compute_user_analytics(user_id: int) -> dict:
    """Compute dashboard summary, weekly series, exercise distribution,
    and recent rows from SQLite."""
    db = get_db()

    totals = db.execute(
        """
        SELECT
            COUNT(*) AS total_workouts,
            COALESCE(SUM(total_reps), 0) AS total_reps,
            COALESCE(SUM(duration), 0) AS total_duration,
            COALESCE(SUM(total_sets), 0) AS total_sets
        FROM workout_sessions
        WHERE user_id = ?
        """,
        (user_id,),
    ).fetchone()

    # Recent workout sessions
    recent_rows = db.execute(
        """
        SELECT id, exercise_key, exercise_name, total_reps, total_sets,
               target_reps, target_sets, duration, completed_at, status
        FROM workout_sessions
        WHERE user_id = ?
        ORDER BY datetime(completed_at) DESC, id DESC
        LIMIT 6
        """,
        (user_id,),
    ).fetchall()

    recent_sessions = [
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
        }
        for row in recent_rows
    ]

    # Last 7 calendar days activity
    today = date.today()
    day_keys = [(today - timedelta(days=i)).isoformat() for i in range(6, -1, -1)]
    day_labels = [(today - timedelta(days=i)).strftime("%a") for i in range(6, -1, -1)]

    weekly_rows = db.execute(
        """
        SELECT
            date(completed_at) AS workout_day,
            COUNT(*) AS workouts,
            COALESCE(SUM(total_reps), 0) AS reps,
            COALESCE(SUM(duration), 0) AS duration_sec
        FROM workout_sessions
        WHERE user_id = ?
          AND date(completed_at) >= date(?)
        GROUP BY date(completed_at)
        """,
        (user_id, day_keys[0]),
    ).fetchall()

    weekly_map = {row["workout_day"]: row for row in weekly_rows}
    weekly_workouts = [
        int(weekly_map[d]["workouts"]) if d in weekly_map else 0 for d in day_keys
    ]
    weekly_reps = [
        int(weekly_map[d]["reps"]) if d in weekly_map else 0 for d in day_keys
    ]
    weekly_minutes = [
        round(float(weekly_map[d]["duration_sec"]) / 60.0, 1)
        if d in weekly_map
        else 0.0
        for d in day_keys
    ]

    # Exercise-wise distribution, including zero-filled exercises for clarity.
    dist_rows = db.execute(
        """
        SELECT
            exercise_key,
            exercise_name,
            COUNT(*) AS sessions,
            COALESCE(SUM(total_reps), 0) AS reps
        FROM workout_sessions
        WHERE user_id = ?
        GROUP BY exercise_key, exercise_name
        ORDER BY sessions DESC, reps DESC
        """,
        (user_id,),
    ).fetchall()

    distribution = [
        {
            "exercise_key": row["exercise_key"],
            "exercise_name": row["exercise_name"],
            "sessions": int(row["sessions"]),
            "reps": int(row["reps"]),
        }
        for row in dist_rows
    ]

    # Compute current workout streak from distinct workout dates
    date_rows = db.execute(
        """
        SELECT DISTINCT date(completed_at) AS workout_day
        FROM workout_sessions
        WHERE user_id = ?
        ORDER BY workout_day DESC
        """,
        (user_id,),
    ).fetchall()
    active_days = {row["workout_day"] for row in date_rows if row["workout_day"]}
    streak = 0
    cursor_day = today
    if cursor_day.isoformat() not in active_days:
        cursor_day = today - timedelta(days=1)
    while cursor_day.isoformat() in active_days:
        streak += 1
        cursor_day -= timedelta(days=1)

    total_duration = int(totals["total_duration"] or 0)
    return {
        "has_data": int(totals["total_workouts"] or 0) > 0,
        "summary": {
            "total_workouts": int(totals["total_workouts"] or 0),
            "total_reps": int(totals["total_reps"] or 0),
            "total_sets": int(totals["total_sets"] or 0),
            "total_duration": total_duration,
            "total_duration_formatted": format_duration(total_duration),
            "streak_days": streak,
        },
        "weekly": {
            "dates": day_keys,
            "labels": day_labels,
            "workouts": weekly_workouts,
            "reps": weekly_reps,
            "duration_minutes": weekly_minutes,
        },
        "distribution": distribution,
        "recent_sessions": recent_sessions,
    }


@dashboard_bp.route("/dashboard")
@login_required
def dashboard_page():
    user = get_current_user()
    analytics = compute_user_analytics(user["id"])
    return render_template(
        "dashboard.html",
        analytics=analytics,
        exercises=EXERCISE_CATALOG,
    )


@dashboard_bp.route("/api/dashboard/stats")
@api_login_required
def dashboard_stats_api():
    user = get_current_user()
    try:
        analytics = compute_user_analytics(user["id"])
        return jsonify({"ok": True, "data": analytics})
    except sqlite3.Error as exc:
        return jsonify(
            {"ok": False, "error": f"Database error loading dashboard stats: {exc}"}
        ), 500

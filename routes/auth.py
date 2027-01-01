
"""Authentication routes: landing, registration, login, logout, and access guards."""

import re
import sqlite3
from functools import wraps

from flask import (
    Blueprint,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

from database.db import get_db
from detection.rep_counter import EXERCISE_CATALOG

auth_bp = Blueprint("auth", __name__)

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,30}$")


def get_current_user():
    """Load the logged-in user row for the current request, or None."""
    if hasattr(g, "user"):
        return g.user
    user_id = session.get("user_id")
    if not user_id:
        g.user = None
        return None
    db = get_db()
    user = db.execute(
        "SELECT id, name, email, username, created_at FROM users WHERE id = ?",
        (user_id,),
    ).fetchone()
    if user is None:
        session.clear()
    g.user = user
    return user


def login_required(view):
    """Protect HTML routes so unauthenticated users are redirected to login."""

    @wraps(view)
    def wrapped(*args, **kwargs):
        if get_current_user() is None:
            flash("Please log in to access your FITAI workspace.", "warning")
            return redirect(url_for("auth.login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


def api_login_required(view):
    """Protect JSON API routes with a clean 401 JSON response."""

    @wraps(view)
    def wrapped(*args, **kwargs):
        if get_current_user() is None:
            return jsonify(
                {"ok": False, "error": "Authentication required. Please log in."}
            ), 401
        return view(*args, **kwargs)

    return wrapped


@auth_bp.before_app_request
def load_logged_in_user():
    get_current_user()


@auth_bp.route("/")
def index():
    return render_template("index.html", exercises=EXERCISE_CATALOG)


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if get_current_user() is not None:
        return redirect(url_for("dashboard.dashboard_page"))

    if request.method == "POST":
        identifier = (request.form.get("identifier") or "").strip()
        password = request.form.get("password") or ""

        if not identifier or not password:
            flash("Please enter your email/username and password.", "error")
            return render_template("login.html", identifier=identifier), 400

        try:
            db = get_db()
            user = db.execute(
                """
                SELECT id, name, email, username, password_hash
                FROM users
                WHERE lower(email) = lower(?) OR lower(username) = lower(?)
                """,
                (identifier, identifier),
            ).fetchone()
        except sqlite3.Error:
            flash(
                (
                    "A database error occurred while creating your account. "
                    "Please try again."
                ),
                "error",
            )
            return render_template("login.html", identifier=identifier), 500

        if user is None or not check_password_hash(user["password_hash"], password):
            flash(
                "Invalid email/username or password. Please check your credentials.",
                "error",
            )
            return render_template("login.html", identifier=identifier), 401

        session.clear()
        session["user_id"] = user["id"]
        session["user_name"] = user["name"]

        next_url = request.args.get("next") or ""
        if next_url.startswith("/") and not next_url.startswith("//"):
            return redirect(next_url)
        return redirect(url_for("dashboard.dashboard_page"))

    return render_template("login.html", identifier="")


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if get_current_user() is not None:
        return redirect(url_for("dashboard.dashboard_page"))

    if request.method == "POST":
        name = (request.form.get("name") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        username = (request.form.get("username") or "").strip()
        password = request.form.get("password") or ""
        confirm_password = request.form.get("confirm_password") or ""

        form_values = {"name": name, "email": email, "username": username}
        errors = []

        if len(name) < 2 or len(name) > 80:
            errors.append("Full name must be between 2 and 80 characters.")
        if not EMAIL_RE.match(email):
            errors.append("Please enter a valid email address.")
        if not USERNAME_RE.match(username):
            errors.append(
                "Username must be 3–30 characters (letters, numbers, _, ., or -)."
            )
        if len(password) < 6:
            errors.append("Password must be at least 6 characters long.")
        if password != confirm_password:
            errors.append("Password and Confirm Password do not match.")

        if errors:
            for err in errors:
                flash(err, "error")
            return render_template("register.html", form_values=form_values), 400

        try:
            db = get_db()
            existing = db.execute(
                """
                SELECT email, username FROM users
                WHERE lower(email) = lower(?) OR lower(username) = lower(?)
                """,
                (email, username),
            ).fetchone()

            if existing is not None:
                if existing["email"].lower() == email.lower():
                    flash("An account with this email address already exists.", "error")
                else:
                    flash(
                        "That username is already taken. Please choose another.",
                        "error",
                    )
                return render_template("register.html", form_values=form_values), 409

            password_hash = generate_password_hash(password)
            cursor = db.execute(
                """
                INSERT INTO users (name, email, username, password_hash)
                VALUES (?, ?, ?, ?)
                """,
                (name, email, username, password_hash),
            )
            db.commit()

            session.clear()
            session["user_id"] = cursor.lastrowid
            session["user_name"] = name
            flash(f"Welcome to FITAI, {name}! Your account is ready.", "success")
            return redirect(url_for("dashboard.dashboard_page"))
        except sqlite3.IntegrityError:
            flash("An account with that email or username already exists.", "error")
            return render_template("register.html", form_values=form_values), 409
        except sqlite3.Error:
            flash(
                (
                    "A database error occurred while creating your account. "
                    "Please try again."
                ),
                "error",
            )
            return render_template("register.html", form_values=form_values), 500

    return render_template("register.html", form_values={})


@auth_bp.route("/logout", methods=["POST", "GET"])
def logout():
    user_id = session.get("user_id")
    if user_id:
        try:
            from routes.workout import clear_user_tracker

            clear_user_tracker(user_id)
        except Exception:
            pass
    session.clear()
    flash("You have been logged out securely.", "success")
    return redirect(url_for("auth.index"))

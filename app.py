"""FITAI AI Gym Coach — Flask application entry point."""

from flask import Flask, jsonify, render_template, request

from config import Config
from database.db import init_app as init_db_app
from routes.auth import auth_bp
from routes.dashboard import dashboard_bp
from routes.profile import profile_bp
from routes.workout import workout_bp


def create_app(config_class=Config) -> Flask:
    app = Flask(__name__)
    app.config.from_object(config_class)

    # Initialize SQLite database schema automatically on startup
    init_db_app(app)

    # Register blueprints
    app.register_blueprint(auth_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(workout_bp)
    app.register_blueprint(profile_bp)

    @app.errorhandler(404)
    def handle_not_found(err):
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": "API endpoint not found."}), 404
        return render_template("error.html", code=404, message="The page you requested could not be found."), 404

    @app.errorhandler(413)
    def handle_too_large(err):
        return jsonify({"ok": False, "error": "Uploaded frame payload exceeded the allowed size."}), 413

    @app.errorhandler(500)
    def handle_server_error(err):
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": "An internal server error occurred."}), 500
        return render_template("error.html", code=500, message="Something went wrong on the server."), 500

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)

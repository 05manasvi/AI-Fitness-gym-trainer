
"""Additional automated tests for FITAI authentication routes."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app import create_app
from config import Config


class TestAuthRoutes(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()

        class TestConfig(Config):
            TESTING = True
            DATABASE_PATH = str(
                Path(self.tmpdir.name) / "test_auth.db"
            )
            SECRET_KEY = "auth-test-secret-key"

        self.app = create_app(TestConfig)
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmpdir.cleanup()

    def register_user(self, **overrides):
        data = {
            "name": "Test User",
            "email": "test@example.com",
            "username": "test_user",
            "password": "password123",
            "confirm_password": "password123",
        }
        data.update(overrides)
        return self.client.post("/register", data=data)

    def test_login_page_renders(self):
        response = self.client.get("/login")
        self.assertEqual(response.status_code, 200)

    def test_register_page_renders(self):
        response = self.client.get("/register")
        self.assertEqual(response.status_code, 200)

    def test_registration_rejects_missing_fields(self):
        response = self.client.post("/register", data={})
        self.assertEqual(response.status_code, 400)

    def test_registration_rejects_invalid_email(self):
        response = self.register_user(email="invalid-email")
        self.assertEqual(response.status_code, 400)

    def test_registration_rejects_short_username(self):
        response = self.register_user(username="ab")
        self.assertEqual(response.status_code, 400)

    def test_registration_rejects_short_password(self):
        response = self.register_user(
            password="12345",
            confirm_password="12345",
        )
        self.assertEqual(response.status_code, 400)

    def test_registration_rejects_password_mismatch(self):
        response = self.register_user(
            confirm_password="different123"
        )
        self.assertEqual(response.status_code, 400)

    def test_registration_rejects_duplicate_username(self):
        self.register_user()
        self.client.post("/logout")

        response = self.register_user(
            email="another@example.com",
            username="TEST_USER",
        )

        self.assertEqual(response.status_code, 409)

    def test_login_rejects_missing_credentials(self):
        response = self.client.post("/login", data={})
        self.assertEqual(response.status_code, 400)

    def test_login_succeeds_with_email(self):
        self.register_user()
        self.client.post("/logout")

        response = self.client.post(
            "/login",
            data={
                "identifier": "test@example.com",
                "password": "password123",
            },
        )

        self.assertEqual(response.status_code, 302)
        self.assertIn("/dashboard", response.headers["Location"])

    def test_login_rejects_unknown_user(self):
        response = self.client.post(
            "/login",
            data={
                "identifier": "unknown_user",
                "password": "password123",
            },
        )
        self.assertEqual(response.status_code, 401)

    def test_authenticated_user_is_redirected_from_login(self):
        self.register_user()

        response = self.client.get("/login")

        self.assertEqual(response.status_code, 302)
        self.assertIn("/dashboard", response.headers["Location"])

    def test_authenticated_user_is_redirected_from_register(self):
        self.register_user()

        response = self.client.get("/register")

        self.assertEqual(response.status_code, 302)
        self.assertIn("/dashboard", response.headers["Location"])

    def test_logout_clears_session(self):
        self.register_user()

        response = self.client.post("/logout")

        self.assertEqual(response.status_code, 302)

        with self.client.session_transaction() as session:
            self.assertNotIn("user_id", session)
            self.assertNotIn("user_name", session)

    def test_username_and_email_are_case_insensitive(self):
        self.register_user()
        self.client.post("/logout")

        response = self.client.post(
            "/login",
            data={
                "identifier": "TEST@EXAMPLE.COM",
                "password": "password123",
            },
        )

        self.assertEqual(response.status_code, 302)

    def test_duplicate_email_is_case_insensitive(self):
        self.register_user()
        self.client.post("/logout")

        response = self.register_user(
            email="TEST@EXAMPLE.COM",
            username="another_user",
        )

        self.assertEqual(response.status_code, 409)


if __name__ == "__main__":
    unittest.main(verbosity=2)

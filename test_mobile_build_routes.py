import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from flask import Flask
from flask_login import LoginManager, UserMixin

from dashboard.routes.mobile import mobile
from dashboard.services.mobile_build import (
    get_mobile_build_state,
    _resolve_build_options,
    _run_build_job,
    _run_flutter_build,
)


class _TestUser(UserMixin):
    id = "test-admin"


class MobileBuildRouteTests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(
            __name__,
            template_folder=str(
                Path(__file__).resolve().parent / "dashboard" / "templates"
            ),
        )
        self.app.config.update(TESTING=True, SECRET_KEY="test-secret")
        login_manager = LoginManager()
        login_manager.init_app(self.app)
        login_manager.login_view = "login"

        @login_manager.user_loader
        def load_user(user_id):
            return _TestUser() if user_id == _TestUser.id else None

        @self.app.get("/login")
        def login():
            return "login"

        for endpoint in (
            "home.index",
            "training.index",
            "performance.index",
            "classification.index",
            "auth.about",
            "auth.logout",
        ):
            self.app.add_url_rule(
                f"/stub/{endpoint.replace('.', '/')}",
                endpoint=endpoint,
                view_func=lambda: "stub",
            )

        self.app.register_blueprint(mobile)
        self.client = self.app.test_client()

    def _login(self):
        with self.client.session_transaction() as session:
            session["_user_id"] = _TestUser.id
            session["_fresh"] = True

    def test_mobile_builder_requires_login(self):
        response = self.client.get("/mobile-app")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.location)

    def test_build_submission_requires_session_csrf_token(self):
        self._login()
        page = self.client.get("/mobile-app")
        token = re.search(
            r'name="csrf_token" value="([^"]+)"',
            page.get_data(as_text=True),
        ).group(1)

        invalid = self.client.post("/mobile-app", data={"csrf_token": "invalid"})
        self.assertEqual(invalid.status_code, 400)

        build_options = {
            "output_directory": r"C:\Users\farmer\Downloads",
            "apk_filename": "banana-field-test.apk",
        }
        with patch("dashboard.routes.mobile.start_mobile_build", return_value=True) as start:
            accepted = self.client.post(
                "/mobile-app",
                data={"csrf_token": token, **build_options},
            )
        self.assertEqual(accepted.status_code, 302)
        start.assert_called_once_with(
            build_options["output_directory"],
            build_options["apk_filename"],
        )

    def test_mobile_page_shows_save_folder_and_filename_inputs(self):
        self._login()
        response = self.client.get("/mobile-app")
        page = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn('name="output_directory"', page)
        self.assertIn('name="apk_filename"', page)
        self.assertIn('id="browse-output-directory"', page)
        self.assertIn("fa-folder-open", page)
        self.assertIn('aria-label="Choose a save folder"', page)
        self.assertIn("mobile-app-hero", page)
        self.assertIn("mobile-status-card", page)
        self.assertIn(".apk", page)

    def test_folder_picker_requires_csrf_and_returns_selected_path(self):
        self._login()
        page = self.client.get("/mobile-app").get_data(as_text=True)
        token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)

        with patch(
            "dashboard.routes.mobile.choose_output_directory",
            return_value=r"C:\Users\farmer\Downloads",
        ) as choose:
            invalid = self.client.post(
                "/api/mobile-app/browse-folder",
                data={"csrf_token": "invalid"},
            )
            accepted = self.client.post(
                "/api/mobile-app/browse-folder",
                data={"csrf_token": token},
            )

        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(accepted.status_code, 200)
        self.assertEqual(accepted.json["path"], r"C:\Users\farmer\Downloads")
        self.assertFalse(accepted.json["cancelled"])
        choose.assert_called_once()

    def test_build_rejects_path_separators_in_filename(self):
        self._login()
        page = self.client.get("/mobile-app").get_data(as_text=True)
        token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)

        response = self.client.post(
            "/mobile-app",
            data={
                "csrf_token": token,
                "output_directory": r"C:\Users\farmer\Downloads",
                "apk_filename": r"..\other.apk",
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("valid APK filename", response.get_data(as_text=True))

    def test_build_options_resolve_folder_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            output_directory = Path(directory)
            resolved_directory, filename = _resolve_build_options(
                directory,
                "field-test.apk",
            )
            self.assertEqual(resolved_directory, output_directory.resolve())
            self.assertEqual(filename, "field-test.apk")

            (output_directory / filename).write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "already exists"):
                _resolve_build_options(directory, filename)

    def test_build_job_saves_apk_to_custom_folder_and_filename(self):
        with tempfile.TemporaryDirectory() as directory:
            mobile_root = Path(directory) / "mobile_app"
            mobile_root.mkdir()
            (mobile_root / "pubspec.yaml").touch()
            built_apk = (
                mobile_root
                / "build"
                / "app"
                / "outputs"
                / "flutter-apk"
                / "app-release.apk"
            )
            built_apk.parent.mkdir(parents=True)
            built_apk.write_bytes(b"test APK")
            output_directory = Path(directory) / "custom" / "downloads"
            exporter = SimpleNamespace(
                DEFAULT_ASSET_DIR=mobile_root / "assets" / "models",
                export_mobile_models=lambda asset_dir: None,
            )
            with (
                patch("dashboard.services.mobile_build.MOBILE_ROOT", mobile_root),
                patch("dashboard.services.mobile_build._find_flutter"),
                patch(
                    "dashboard.services.mobile_build._run_flutter_build",
                    return_value=subprocess.CompletedProcess([], 0, "", ""),
                ),
                patch.dict(
                    sys.modules,
                    {"model.export_mobile_models": exporter},
                ),
            ):
                _run_build_job(output_directory, "farmer-test.apk")

            artifact = output_directory / "farmer-test.apk"
            self.assertEqual(artifact.read_bytes(), b"test APK")
            self.assertEqual(
                Path(get_mobile_build_state()["artifact_path"]),
                artifact,
            )

    def test_download_only_serves_the_recorded_artifact(self):
        self._login()
        with (
            tempfile.TemporaryDirectory() as directory,
            tempfile.TemporaryDirectory() as artifact_root_directory,
        ):
            output_directory = Path(directory)
            artifact_root = Path(artifact_root_directory)
            artifact = output_directory / "detector.apk"
            artifact.write_bytes(b"APK")
            with (
                patch("dashboard.routes.mobile.ARTIFACT_ROOT", artifact_root),
                patch(
                    "dashboard.routes.mobile.get_mobile_build_state",
                    return_value={"artifact_path": str(artifact)},
                ),
            ):
                response = self.client.get("/mobile-app/download")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.data, b"APK")
                response.close()

    def test_flutter_build_uses_supported_release_arguments(self):
        with patch("dashboard.services.mobile_build.subprocess.run") as run:
            _run_flutter_build(Path("flutter"))

        arguments = run.call_args.args[0]
        self.assertIn("build", arguments)
        self.assertIn("apk", arguments)
        self.assertIn("--release", arguments)
        self.assertIn("--target-platform=android-arm,android-arm64", arguments)
        self.assertFalse(any(argument.startswith("--build-dir") for argument in arguments))


if __name__ == "__main__":
    unittest.main()

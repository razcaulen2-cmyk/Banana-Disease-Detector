import logging
import os
import re
import shutil
import subprocess
import threading
import uuid
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOBILE_ROOT = PROJECT_ROOT / "mobile_app"
ARTIFACT_ROOT = MOBILE_ROOT / "artifacts"
_BUILD_LOCK = threading.Lock()
_BUILD_STATE = {
    "in_progress": False,
    "progress": 0,
    "status": "",
    "error": None,
    "artifact_path": None,
    "updated_at": None,
}


def _update_state(**values):
    with _BUILD_LOCK:
        _BUILD_STATE.update(values)
        _BUILD_STATE["updated_at"] = datetime.now().astimezone().isoformat()


def get_mobile_build_state():
    with _BUILD_LOCK:
        return dict(_BUILD_STATE)


def get_default_apk_filename():
    build_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    return f"banana-disease-detector-{build_id}.apk"


def _resolve_build_options(output_directory, apk_filename):
    if not isinstance(apk_filename, str):
        raise ValueError("Enter an APK filename.")
    apk_filename = apk_filename.strip()
    filename_stem = apk_filename[:-4].split(".", 1)[0].upper()
    invalid_filename = (
        len(apk_filename) > 120
        or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9 ._-]*\.apk",
            apk_filename,
            re.IGNORECASE,
        )
        or filename_stem in {"CON", "PRN", "AUX", "NUL"}
        or re.fullmatch(r"(COM|LPT)[1-9]", filename_stem)
    )
    if invalid_filename:
        raise ValueError(
            "Enter a valid APK filename using letters, numbers, spaces, dots, "
            "underscores, or hyphens; include the .apk extension."
        )

    if not isinstance(output_directory, str):
        raise ValueError("Enter a folder path on the computer running the dashboard.")
    output_directory = output_directory.strip()
    if not output_directory or len(output_directory) > 500:
        raise ValueError(
            "Enter a folder path on the computer running the dashboard "
            "(up to 500 characters)."
        )

    directory = Path(output_directory).expanduser()
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    directory = directory.resolve()
    if directory.exists() and not directory.is_dir():
        raise ValueError("The save location exists but is not a folder.")
    if (directory / apk_filename).exists():
        raise ValueError(
            "A file with that name already exists in the selected folder. "
            "Choose a different name to avoid overwriting it."
        )
    return directory, apk_filename


def choose_output_directory(initial_directory):
    import tkinter as tk
    from tkinter import filedialog

    initial_directory = Path(initial_directory).expanduser()
    if not initial_directory.is_absolute():
        initial_directory = PROJECT_ROOT / initial_directory
    if not initial_directory.is_dir():
        initial_directory = ARTIFACT_ROOT if ARTIFACT_ROOT.is_dir() else PROJECT_ROOT

    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update_idletasks()
        return filedialog.askdirectory(
            parent=root,
            initialdir=str(initial_directory),
            mustexist=False,
        )
    except tk.TclError as error:
        raise RuntimeError(
            "The folder chooser could not open on the computer running the dashboard."
        ) from error
    finally:
        if root is not None:
            try:
                root.destroy()
            except tk.TclError:
                pass


def _find_flutter():
    flutter = shutil.which("flutter")
    if flutter:
        return Path(flutter)

    candidates = []
    flutter_root = os.environ.get("FLUTTER_ROOT")
    if flutter_root:
        candidates.extend(
            [
                Path(flutter_root) / "bin" / "flutter.bat",
                Path(flutter_root) / "bin" / "flutter",
            ]
        )

    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        candidates.append(
            Path(local_app_data)
            / "Programs"
            / "Flutter"
            / "flutter"
            / "bin"
            / "flutter.bat"
        )

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Flutter was not found. Install Flutter and add its bin folder to PATH, "
        "or set FLUTTER_ROOT, then restart the dashboard."
    )


def _build_environment():
    environment = os.environ.copy()
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        sdk_path = Path(local_app_data) / "Android" / "Sdk"
        if sdk_path.is_dir():
            environment.setdefault("ANDROID_HOME", str(sdk_path))
            environment.setdefault("ANDROID_SDK_ROOT", str(sdk_path))

        java_dirs = sorted(
            (Path(local_app_data) / "Programs" / "Microsoft").glob("jdk-17*")
        )
        for java_dir in java_dirs:
            if (java_dir / "bin" / "java.exe").is_file():
                environment.setdefault("JAVA_HOME", str(java_dir))
                environment["PATH"] = (
                    str(java_dir / "bin") + os.pathsep + environment.get("PATH", "")
                )
                break

    return environment


def _run_flutter_build(flutter: Path):
    arguments = [
        str(flutter),
        "build",
        "apk",
        "--release",
        "--target-platform=android-arm,android-arm64",
    ]
    if os.name == "nt" and flutter.suffix.lower() in {".bat", ".cmd"}:
        command = "call " + subprocess.list2cmdline(arguments)
        arguments = [
            os.environ.get("COMSPEC", "cmd.exe"),
            "/d",
            "/s",
            "/c",
            command,
        ]
    return subprocess.run(
        arguments,
        cwd=MOBILE_ROOT,
        env=_build_environment(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=1800,
        check=False,
    )


def _run_build_job(output_directory, apk_filename):
    try:
        if not (MOBILE_ROOT / "pubspec.yaml").is_file():
            raise FileNotFoundError(
                "The Flutter mobile client is not set up yet (mobile_app/pubspec.yaml "
                "is missing)."
            )

        _update_state(
            progress=10,
            status="Exporting and checking the offline disease models...",
            error=None,
            artifact_path=None,
        )
        original_path = os.environ.get("PATH")
        try:
            from model.export_mobile_models import (
                DEFAULT_ASSET_DIR,
                export_mobile_models,
            )

            export_mobile_models(asset_dir=DEFAULT_ASSET_DIR)
        finally:
            if original_path is None:
                os.environ.pop("PATH", None)
            else:
                os.environ["PATH"] = original_path

        flutter = _find_flutter()
        _update_state(progress=20, status="Building the Android APK...")

        result = _run_flutter_build(flutter)
        if result.returncode != 0:
            output = (result.stderr or result.stdout or "").strip()
            raise RuntimeError(
                "Flutter APK build failed. Review the build output and Android "
                f"SDK setup. Last output:\n{output[-4000:]}"
            )

        built_apk = (
            MOBILE_ROOT / "build" / "app" / "outputs" / "flutter-apk" / "app-release.apk"
        )
        if not built_apk.is_file():
            raise FileNotFoundError(
                "Flutter reported a successful build but the expected APK was not "
                f"created at {built_apk}."
            )

        output_directory.mkdir(parents=True, exist_ok=True)
        artifact = output_directory / apk_filename
        with built_apk.open("rb") as source, artifact.open("xb") as destination:
            shutil.copyfileobj(source, destination)

        _update_state(
            in_progress=False,
            progress=100,
            status="APK is ready to download.",
            error=None,
            artifact_path=str(artifact),
        )
    except Exception as error:
        logging.exception("Mobile APK build failed")
        _update_state(
            in_progress=False,
            status="APK build failed.",
            error=str(error),
        )
    finally:
        with _BUILD_LOCK:
            _BUILD_STATE["in_progress"] = False
            _BUILD_STATE["updated_at"] = datetime.now().astimezone().isoformat()


def start_mobile_build(output_directory=None, apk_filename=None):
    if output_directory is None:
        output_directory = str(ARTIFACT_ROOT)
    if apk_filename is None:
        apk_filename = get_default_apk_filename()
    output_directory, apk_filename = _resolve_build_options(
        output_directory,
        apk_filename,
    )

    with _BUILD_LOCK:
        if _BUILD_STATE["in_progress"]:
            return False
        _BUILD_STATE.update(
            {
                "in_progress": True,
                "progress": 0,
                "status": "Starting APK build...",
                "error": None,
                "artifact_path": None,
                "updated_at": datetime.now().astimezone().isoformat(),
            }
        )

    threading.Thread(
        target=_run_build_job,
        args=(output_directory, apk_filename),
        daemon=True,
    ).start()
    return True

import hmac
import secrets
from pathlib import Path

from flask import (
    Blueprint,
    abort,
    flash,
    jsonify,
    request,
    redirect,
    render_template,
    send_file,
    session,
    url_for,
)
from flask_login import login_required

from dashboard.services.mobile_build import (
    ARTIFACT_ROOT,
    choose_output_directory,
    get_default_apk_filename,
    get_mobile_build_state,
    start_mobile_build,
)


mobile = Blueprint("mobile", __name__)


@mobile.route("/mobile-app", methods=["GET", "POST"])
@login_required
def index():
    token = session.get("mobile_build_csrf")
    if not token:
        token = secrets.token_urlsafe(32)
        session["mobile_build_csrf"] = token

    if request.method == "POST":
        provided = request.form.get("csrf_token", "")
        if not hmac.compare_digest(token, provided):
            abort(400, description="Invalid or expired form token.")
        output_directory = request.form.get("output_directory", "")
        apk_filename = request.form.get("apk_filename", "")
        try:
            started = start_mobile_build(output_directory, apk_filename)
        except ValueError as error:
            flash(str(error), "error")
            return _render_mobile_page(
                token,
                output_directory,
                apk_filename,
            )
        if started:
            flash("APK build started. You can monitor its progress below.", "info")
        else:
            flash("An APK build is already running.", "warning")
        return redirect(url_for("mobile.index"))

    return _render_mobile_page(
        token,
        str(ARTIFACT_ROOT),
        get_default_apk_filename(),
    )


def _render_mobile_page(token, output_directory, apk_filename):
    return render_template(
        "mobile.html",
        csrf_token=token,
        build_state=get_mobile_build_state(),
        apk_available=_available_artifact() is not None,
        output_directory=output_directory,
        apk_filename=apk_filename,
    )


@mobile.post("/api/mobile-app/browse-folder")
@login_required
def browse_output_folder():
    provided = request.form.get("csrf_token", "")
    token = session.get("mobile_build_csrf", "")
    if not token or not hmac.compare_digest(token, provided):
        abort(400, description="Invalid or expired form token.")

    try:
        initial_directory = request.form.get(
            "output_directory",
            str(ARTIFACT_ROOT),
        )
        selected_directory = choose_output_directory(initial_directory)
    except RuntimeError as error:
        return jsonify({"error": str(error)}), 503

    return jsonify(
        {
            "path": selected_directory,
            "cancelled": not bool(selected_directory),
        }
    )


@mobile.get("/api/mobile-build-progress")
@login_required
def build_progress():
    state = get_mobile_build_state()
    artifact = _available_artifact(state.get("artifact_path"))
    return jsonify(
        {
            "in_progress": state["in_progress"],
            "progress": state["progress"],
            "status": state["status"],
            "error": state["error"],
            "updated_at": state["updated_at"],
            "download_url": url_for("mobile.download") if artifact else None,
        }
    )


@mobile.get("/mobile-app/download")
@login_required
def download():
    artifact = _available_artifact()
    if artifact is None:
        abort(404)
    return send_file(
        artifact,
        as_attachment=True,
        download_name=artifact.name,
        mimetype="application/vnd.android.package-archive",
    )


def _available_artifact(path=None):
    if path is None:
        path = get_mobile_build_state().get("artifact_path")
    if not path:
        return None
    candidate = Path(path).resolve()
    if candidate.suffix.lower() != ".apk" or not candidate.is_file():
        return None
    return candidate

from flask import Blueprint, flash, redirect, render_template, request, session, url_for
from flask_login import current_user, login_required, login_user, logout_user


def create_auth_blueprint(user_class, authenticate):
    auth = Blueprint("auth", __name__)

    @auth.route("/login", methods=["GET", "POST"])
    def login():
        if current_user.is_authenticated:
            return redirect(url_for("home.index"))

        if request.method == "POST":
            username = request.form.get("username")
            password = request.form.get("password")
            user = authenticate(username, password)
            if user:
                login_user(user_class(user["id"], user["username"]))
                session["username"] = user["username"]
                flash("Login successful!", "success")
                next_page = request.args.get("next")
                return redirect(next_page) if next_page else redirect(url_for("home.index"))

            flash("Invalid credentials. Check your username/password.", "error")

        return render_template("login.html")

    @auth.route("/logout")
    @login_required
    def logout():
        logout_user()
        session.clear()
        flash("You have been logged out.", "info")
        return redirect(url_for("auth.login"))

    @auth.route("/about")
    @login_required
    def about():
        return render_template("about.html")

    return auth
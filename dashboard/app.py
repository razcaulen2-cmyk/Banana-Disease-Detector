import os
import sys
import threading
import logging

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from flask import Flask, session
from flask_login import LoginManager, UserMixin
import mysql.connector
import bcrypt
from settings import get_database_config, get_flask_secret_key

from dashboard.routes.api import create_training_api, dataset_api

from dashboard.routes.classification import create_classification_blueprint
from dashboard.services.presentation import (
    generate_basic_charts,
    generate_confusion_matrix_plot,
    image_to_base64,
)
from dashboard.routes.auth import create_auth_blueprint
from dashboard.routes.home import create_home_blueprint
from dashboard.routes.mobile import mobile
from dashboard.routes.performance import create_performance_blueprint
from dashboard.routes.training import create_training_blueprint
from dashboard.services.model import (
    clear_model_cache,
    get_cached_chart,
    get_cached_model,
    get_cached_scaler,
    get_cached_visual,
    get_training_result_path,
    has_training_history,
    load_ablation_results,
    load_training_results,
    save_training_results,
)

training_state = {
    'in_progress': False,
    'progress': 0,
    'status': '',
    'result': None,
    'error': None,
    'mode': 'training',
    'last_update': None
}
training_lock = threading.Lock()

app = Flask(__name__)
app.config.update(
    SECRET_KEY=get_flask_secret_key(),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("BANANA_ENV", "development").lower()
    == "production",
)
app.config['UPLOAD_FOLDER'] = os.path.join(PROJECT_ROOT, 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024
app.register_blueprint(dataset_api)
app.register_blueprint(create_training_api(training_state, training_lock))

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'auth.login'



class User(UserMixin):
    def __init__(self, id, username):
        self.id = id
        self.username = username


@login_manager.user_loader
def load_user(user_id):
    return User(user_id, session.get('username'))


def authenticate(username, password):
    try:
        print(f"[PERF] Authenticating user: {username}")
        conn = mysql.connector.connect(**get_database_config())
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM admins WHERE username=%s", (username,))
        user = cursor.fetchone()
        cursor.close()
        conn.close()

        if user:
            if bcrypt.checkpw(password.encode(), user["password"].encode()):
                print(f"[PERF] User {username} authenticated successfully")
                return user
        print(f"[PERF] Authentication failed for user {username}")
        return None
    except RuntimeError:
        raise
    except mysql.connector.Error as e:
        logging.exception("Authentication could not be completed: %s", e)
        print(f"[PERF] Database connection error: {e}")
        return None


app.register_blueprint(create_auth_blueprint(User, authenticate))

app.register_blueprint(mobile)



app.register_blueprint(create_home_blueprint(get_cached_chart, generate_basic_charts, image_to_base64))
app.register_blueprint(create_classification_blueprint(
    get_cached_model,
    get_cached_scaler,
    image_to_base64,
))




app.register_blueprint(create_performance_blueprint(
    load_training_results,
    load_ablation_results,
    get_training_result_path,
    get_cached_visual,
    generate_confusion_matrix_plot,
))
app.register_blueprint(create_training_blueprint(
    training_state,
    training_lock,
    has_training_history,
    save_training_results,
    clear_model_cache,
    get_cached_model,
    get_cached_scaler,
))

from User import user_bp
app.register_blueprint(user_bp)


if __name__ == '__main__':
    app.run(debug=False, use_reloader=False, host='0.0.0.0', port=5000)
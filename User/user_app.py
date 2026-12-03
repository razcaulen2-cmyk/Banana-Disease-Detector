import os

from flask import Flask, redirect, url_for

from . import user_bp
from .common import PROJECT_ROOT

app = Flask(
    __name__,
    template_folder=os.path.join(PROJECT_ROOT, 'dashboard', 'templates'),
    static_folder=os.path.join(PROJECT_ROOT, 'dashboard', 'static'),
    static_url_path='/static'
)
app.config['SECRET_KEY'] = 'your-secret-key-here-change-in-production'
app.config['UPLOAD_FOLDER'] = os.path.join(PROJECT_ROOT, 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)


@app.route('/home')
def home():
    return redirect(url_for('user_bp.landing'))


@app.route('/logout')
def logout():
    return redirect(url_for('user_bp.landing'))


app.register_blueprint(user_bp)


if __name__ == '__main__':
    app.run(debug=False, use_reloader=False, host='0.0.0.0', port=5001)
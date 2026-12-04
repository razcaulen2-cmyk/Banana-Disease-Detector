# Local configuration

The Flask applications read credentials from environment variables rather than
source files:

- `BANANA_SECRET_KEY`: stable random value used to sign Flask sessions.
- `BANANA_DB_PASSWORD`: password for the MySQL account.
- `BANANA_DB_HOST`, `BANANA_DB_USER`, `BANANA_DB_NAME`: optional MySQL settings
  (defaults: `localhost`, `root`, and `SE2_dashboard`).
- `BANANA_ADMIN_PASSWORD`: required only when `setup_db.py` creates the initial
  admin account or when explicitly resetting it with
  `setup_db.py --reset-admin-password`.
- `BANANA_ENV`: set to `production` to require `BANANA_SECRET_KEY` and enable
  secure session cookies. The default is `development`.

Configure these values in the environment used to launch the app; do not commit
actual credentials. In development, an unset secret key is replaced with a
temporary random key and a warning is logged. Sessions will not survive an app
restart until a stable `BANANA_SECRET_KEY` is configured. The MySQL password is
required when a database connection is attempted.

After setting the variables, start the dashboard from the repository root with:

```powershell
.\.venv\Scripts\python.exe .\dashboard\app.py
```

If the database password previously embedded in the project was a real
credential, rotate it in MySQL and update `BANANA_DB_PASSWORD` before starting
the app.

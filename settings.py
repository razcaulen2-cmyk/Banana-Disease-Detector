import logging
import os
import re
import secrets


logger = logging.getLogger(__name__)


def get_flask_secret_key():
    secret_key = os.environ.get("BANANA_SECRET_KEY")
    if secret_key:
        return secret_key

    if os.environ.get("BANANA_ENV", "development").lower() == "production":
        raise RuntimeError("BANANA_SECRET_KEY must be configured in production.")

    logger.warning(
        "BANANA_SECRET_KEY is unset; using a temporary development key. "
        "Set a stable key to preserve sessions across restarts."
    )
    return secrets.token_hex(32)


def get_database_config(include_database=True):
    password = os.environ.get("BANANA_DB_PASSWORD")
    if password is None:
        raise RuntimeError("BANANA_DB_PASSWORD must be configured to use MySQL.")

    config = {
        "host": os.environ.get("BANANA_DB_HOST", "localhost"),
        "user": os.environ.get("BANANA_DB_USER", "root"),
        "password": password,
        "connection_timeout": 5,
        "autocommit": True,
    }
    if include_database:
        database = os.environ.get("BANANA_DB_NAME", "SE2_dashboard")
        if not re.fullmatch(r"[A-Za-z0-9_]+", database):
            raise ValueError("BANANA_DB_NAME may contain only letters, numbers, and underscores.")
        config["database"] = database
    return config


def get_admin_password():
    password = os.environ.get("BANANA_ADMIN_PASSWORD")
    if not password:
        raise RuntimeError(
            "BANANA_ADMIN_PASSWORD must be configured before creating the admin user."
        )
    return password

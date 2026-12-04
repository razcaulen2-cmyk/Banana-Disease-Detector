import unittest
from unittest.mock import MagicMock, patch

import bcrypt

from setup_db import setup_database


class SetupDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.cursor = MagicMock()
        self.cursor.fetchone.return_value = (1, "admin", "existing-hash")
        self.connection = MagicMock()
        self.connection.cursor.return_value = self.cursor

    @patch("setup_db.get_database_config")
    @patch("setup_db.mysql.connector.connect")
    @patch("setup_db.get_admin_password", return_value="new-password")
    def test_explicit_reset_updates_existing_admin_password(
        self,
        get_admin_password,
        connect,
        get_database_config,
    ):
        connect.return_value = self.connection
        get_database_config.side_effect = [
            {"host": "localhost", "password": "test"},
            {"database": "SE2_dashboard"},
        ]

        self.assertTrue(setup_database(reset_admin_password=True))

        update = next(
            call for call in self.cursor.execute.call_args_list
            if call.args[0].startswith("UPDATE admins SET password")
        )
        stored_hash, username = update.args[1]
        self.assertEqual(username, "admin")
        self.assertTrue(bcrypt.checkpw(b"new-password", stored_hash.encode()))
        get_admin_password.assert_called_once_with()

    @patch("setup_db.get_database_config")
    @patch("setup_db.mysql.connector.connect")
    @patch("setup_db.get_admin_password")
    def test_existing_admin_is_not_changed_without_reset_flag(
        self,
        get_admin_password,
        connect,
        get_database_config,
    ):
        connect.return_value = self.connection
        get_database_config.side_effect = [
            {"host": "localhost", "password": "test"},
            {"database": "SE2_dashboard"},
        ]

        self.assertTrue(setup_database())

        self.assertFalse(any(
            call.args[0].startswith("UPDATE admins SET password")
            for call in self.cursor.execute.call_args_list
        ))
        get_admin_password.assert_not_called()


if __name__ == "__main__":
    unittest.main()

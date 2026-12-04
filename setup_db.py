#!/usr/bin/env python
"""Database setup script - create database and admin user"""

import argparse

import mysql.connector
import bcrypt
from settings import get_admin_password, get_database_config


def setup_database(reset_admin_password=False):
    """Create database and admin table if they don't exist"""
    try:
        # Connect to MySQL server (without database)
        conn = mysql.connector.connect(**get_database_config(include_database=False))
        cursor = conn.cursor()
        
        print("✓ Connected to MySQL server")
        
        # Create database
        database = get_database_config()["database"]
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{database}`")
        print(f"✓ Database '{database}' ready")
        
        # Select the database
        cursor.execute(f"USE `{database}`")
        
        # Create admins table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS admins (
                id INT AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(255) UNIQUE NOT NULL,
                password VARCHAR(255) NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        print("✓ Table 'admins' ready")
        
        # Create classifications table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS classifications (
                id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT NOT NULL,
                prediction VARCHAR(50) NOT NULL,
                confidence FLOAT,
                image_data LONGTEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES admins(id)
            )
        """)
        print("✓ Table 'classifications' ready")
        
        # Check if admin user exists
        cursor.execute("SELECT * FROM admins WHERE username='admin'")
        admin_exists = cursor.fetchone()
        
        if not admin_exists or reset_admin_password:
            admin_password = get_admin_password()
            hashed_password = bcrypt.hashpw(admin_password.encode(), bcrypt.gensalt()).decode()
            if admin_exists:
                cursor.execute(
                    "UPDATE admins SET password = %s WHERE username = %s",
                    (hashed_password, "admin")
                )
                print("✓ Admin password reset from BANANA_ADMIN_PASSWORD")
            else:
                cursor.execute(
                    "INSERT INTO admins (username, password) VALUES (%s, %s)",
                    ("admin", hashed_password)
                )
                print("✓ Admin user created from BANANA_ADMIN_PASSWORD")
            conn.commit()
        else:
            print("✓ Admin user already exists")
        
        cursor.close()
        conn.close()
        
        print("\n✅ Database setup complete!")
        return True
        
    except mysql.connector.Error as err:
        print(f"❌ Database Error: {err}")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_connection():
    """Test the database connection"""
    try:
        conn = mysql.connector.connect(**get_database_config())
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM admins")
        count = cursor.fetchone()[0]
        cursor.close()
        conn.close()
        
        print(f"✓ Test connection successful - {count} admin user(s) found")
        return True
    except Exception as e:
        print(f"❌ Connection test failed: {e}")
        return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set up the application database.")
    parser.add_argument(
        "--reset-admin-password",
        action="store_true",
        help="Reset the existing admin password using BANANA_ADMIN_PASSWORD.",
    )
    args = parser.parse_args()

    print("🗄️  Database Setup Script\n")
    
    if setup_database(reset_admin_password=args.reset_admin_password):
        print("\nTesting connection...")
        test_connection()

#!/usr/bin/env python
"""Database setup script - create database and admin user"""

import mysql.connector
import bcrypt

# MySQL connection details
HOST = "localhost"
USER = "root"
PASSWORD = "R@zcaulen123"
DATABASE = "SE2_dashboard"

def setup_database():
    """Create database and admin table if they don't exist"""
    try:
        # Connect to MySQL server (without database)
        conn = mysql.connector.connect(
            host=HOST,
            user=USER,
            password=PASSWORD
        )
        cursor = conn.cursor()
        
        print("✓ Connected to MySQL server")
        
        # Create database
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DATABASE}")
        print(f"✓ Database '{DATABASE}' ready")
        
        # Select the database
        cursor.execute(f"USE {DATABASE}")
        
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
        
        if not admin_exists:
            # Create admin user with password "password"
            hashed_password = bcrypt.hashpw("password".encode(), bcrypt.gensalt()).decode()
            cursor.execute(
                "INSERT INTO admins (username, password) VALUES (%s, %s)",
                ("admin", hashed_password)
            )
            conn.commit()
            print("✓ Admin user created (username: admin, password: password)")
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
        conn = mysql.connector.connect(
            host=HOST,
            user=USER,
            password=PASSWORD,
            database=DATABASE
        )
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
    print("🗄️  Database Setup Script\n")
    
    if setup_database():
        print("\nTesting connection...")
        test_connection()

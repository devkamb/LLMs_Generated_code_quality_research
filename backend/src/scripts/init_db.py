#!/usr/bin/env python3
"""
Initialize database tables for the Code Translation API
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.models.database import create_tables, create_database_engine
from src.core.config import settings
from sqlalchemy import text 

def test_connection():
    """Test database connection"""
    try:
        engine = create_database_engine()
        with engine.connect() as conn:
            result = conn.execute(text("SELECT VERSION()"))
            version = result.fetchone()[0]
            print(f"Database connection successful!")
            print(f"MySQL version: {version}")
            return True
    except Exception as e:
        print(f"Database connection failed: {e}")
        return False

def initialize_database():
    """Initialize database tables"""
    print("🚀 Initializing Code Translation API Database...")
    print(f"Database URL: {settings.database_url_computed}")
    
    # Test connection first
    if not test_connection():
        print("Cannot proceed without database connection")
        return False
    
    try:
        print("Creating database tables...")
        create_tables()
        print("Database tables created successfully!")
        return True
    except Exception as e:
        print(f"Failed to create database tables: {e}")
        return False

if __name__ == "__main__":
    success = initialize_database()
    sys.exit(0 if success else 1)

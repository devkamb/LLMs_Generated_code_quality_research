#!/usr/bin/env python3
"""
Database migration script for manual operations
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.models.migrations import run_migrations, create_migration

def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python migrate.py upgrade    # Run migrations")
        print("  python migrate.py create 'message'  # Create new migration")
        sys.exit(1)
    
    action = sys.argv[1]
    
    if action == "upgrade":
        print("Running database migrations...")
        run_migrations()
        print("✅ Migrations completed")
        
    elif action == "create":
        if len(sys.argv) < 3:
            print("Please provide a migration message")
            sys.exit(1)
        message = sys.argv[2]
        print(f"Creating migration: {message}...")
        create_migration(message)
        print("✅ Migration created")
        
    else:
        print(f"Unknown action: {action}")
        sys.exit(1)

if __name__ == "__main__":
    main()

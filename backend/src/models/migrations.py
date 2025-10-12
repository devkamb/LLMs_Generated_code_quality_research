from alembic.config import Config
from alembic import command
import os

def run_migrations():
    """Run database migrations"""
    try:
        alembic_cfg = Config("alembic.ini")
        command.upgrade(alembic_cfg, "head")
        print("Database migrations completed successfully")
    except Exception as e:
        print(f"Migration error: {e}")
        raise

def create_migration(message: str):
    """Create a new migration"""
    try:
        alembic_cfg = Config("alembic.ini")
        command.revision(alembic_cfg, autogenerate=True, message=message)
        print(f"Migration '{message}' created successfully")
    except Exception as e:
        print(f"Migration creation error: {e}")
        raise

"""Add full_name and hashed_password to users

Revision ID: 73c9ac638200
Revises: e7846b764fa8
Create Date: 2025-10-10 17:29:28.430182

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '73c9ac638200'
down_revision = 'e7846b764fa8'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Note: full_name and hashed_password are already in the initial migration
    # This is a placeholder migration for the revision chain
    # If you had an older database, you would add:
    # op.add_column('users', sa.Column('full_name', sa.String(255), nullable=True))
    # But since the initial migration already has these fields, this is a no-op
    pass


def downgrade() -> None:
    # Corresponding rollback would be:
    # op.drop_column('users', 'full_name')
    pass
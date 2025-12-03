"""add password reset table

Revision ID: 20251020_215123_add_password_reset_table
Revises: 10d8617db727
Create Date: 2025-10-20 21:51:23.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql

# revision identifiers, used by Alembic.
revision = '20251020_pwd_reset'
down_revision = '10d8617db727'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Create password_resets table
    op.create_table(
        'password_resets',
        sa.Column('id', sa.String(36), primary_key=True),
        sa.Column('user_id', sa.String(36), sa.ForeignKey('users.id', ondelete='CASCADE'), nullable=False),
        sa.Column('email', sa.String(255), nullable=False),
        sa.Column('pin_code', sa.String(6), nullable=False),
        sa.Column('used', sa.Boolean, default=False, nullable=False),
        sa.Column('expires_at', sa.DateTime, nullable=False),
        sa.Column('created_at', sa.DateTime, server_default=sa.func.now(), nullable=False),
        sa.Index('idx_password_resets_user_id', 'user_id'),
        sa.Index('idx_password_resets_email', 'email'),
        sa.Index('idx_password_resets_pin_code', 'pin_code'),
    )


def downgrade() -> None:
    op.drop_table('password_resets')

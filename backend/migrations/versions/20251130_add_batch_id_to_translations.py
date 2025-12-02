"""add batch_id to translations table

Revision ID: 20251130_batch_id
Revises: 20251020_215123_add_password_reset_table
Create Date: 2025-11-30

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '20251130_batch_id'
down_revision = '20251020_215123_add_password_reset_table'
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add batch_id column to translations table for grouping batch translations."""
    op.add_column('translations', sa.Column('batch_id', sa.String(36), nullable=True))
    op.create_index('ix_translations_batch_id', 'translations', ['batch_id'])


def downgrade() -> None:
    """Remove batch_id column from translations table."""
    op.drop_index('ix_translations_batch_id', table_name='translations')
    op.drop_column('translations', 'batch_id')

"""add user tier fields

Revision ID: add_user_tier_fields
Revises: 20251130_add_batch_id_to_translations
Create Date: 2025-12-04 15:54:19

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.sql import text

# revision identifiers, used by Alembic.
revision = 'add_user_tier_fields'
down_revision = '20251130_add_batch_id_to_translations'
branch_labels = None
depends_on = None


def upgrade():
    # Add tier column
    op.add_column('users', sa.Column('tier', sa.String(50), nullable=False, server_default='free'))
    
    # Add translations_today column
    op.add_column('users', sa.Column('translations_today', sa.Integer(), nullable=False, server_default='0'))
    
    # Add last_reset_date column
    op.add_column('users', sa.Column('last_reset_date', sa.DateTime(), nullable=False, server_default=sa.func.now()))
    
    # Update existing users to have default values
    op.execute(text("UPDATE users SET tier='free', translations_today=0, last_reset_date=NOW() WHERE tier IS NULL"))


def downgrade():
    op.drop_column('users', 'last_reset_date')
    op.drop_column('users', 'translations_today')
    op.drop_column('users', 'tier')

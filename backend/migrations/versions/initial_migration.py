"""Initial migration

Revision ID: e7846b764fa8
Revises: 
Create Date: 2025-10-10 17:25:00.590926

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'e7846b764fa8'
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Create users table
    op.create_table(
        'users',
        sa.Column('id', sa.String(36), primary_key=True),
        sa.Column('full_name', sa.String(255), nullable=True),
        sa.Column('email', sa.String(255), nullable=False),
        sa.Column('hashed_password', sa.String(255), nullable=False),
        sa.Column('cli_api_key_hash', sa.String(255), nullable=True),
        sa.Column('is_active', sa.Boolean(), default=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.Column('updated_at', sa.DateTime(), nullable=False),
    )
    op.create_index('ix_users_email', 'users', ['email'], unique=True)
    
    # Create translations table
    op.create_table(
        'translations',
        sa.Column('id', sa.String(36), primary_key=True),
        sa.Column('user_id', sa.String(36), nullable=False),
        sa.Column('source_code', sa.Text(), nullable=False),
        sa.Column('source_lang', sa.String(100), nullable=True),
        sa.Column('target_lang', sa.String(100), nullable=False),
        sa.Column('translated_code', sa.Text(), nullable=True),
        sa.Column('model_used', sa.String(100), nullable=True),
        sa.Column('reasoning_level', sa.String(50), nullable=True),
        sa.Column('prompt_template', sa.String(100), nullable=True),
        sa.Column('run_id', sa.String(100), nullable=True),
        sa.Column('duration_ms', sa.Integer(), nullable=True),
        sa.Column('params', sa.JSON(), nullable=True),
        sa.Column('status', sa.String(50), default='completed'),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('loc_difference', sa.Integer(), nullable=True),
        sa.Column('levenshtein_similarity', sa.String(50), nullable=True),
        sa.Column('cyclomatic_complexity', sa.Integer(), nullable=True),
        sa.Column('readability_score', sa.String(50), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
    )
    op.create_index('ix_translations_user_id', 'translations', ['user_id'])


def downgrade() -> None:
    op.drop_index('ix_translations_user_id', 'translations')
    op.drop_table('translations')
    op.drop_index('ix_users_email', 'users')
    op.drop_table('users')
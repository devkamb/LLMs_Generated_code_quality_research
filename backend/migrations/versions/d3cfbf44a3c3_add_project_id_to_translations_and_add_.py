"""Add project id to translations and add its relationship too

Revision ID: d3cfbf44a3c3
Revises: 20250613_orgs
Create Date: 2025-12-08 17:10:17.110604

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import mysql

# revision identifiers, used by Alembic.
revision = 'd3cfbf44a3c3'
down_revision = '20250613_orgs'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Check if column exists before adding
    conn = op.get_bind()
    inspector = sa.inspect(conn)
    columns = [col['name'] for col in inspector.get_columns('translations')]
    
    if 'project_id' not in columns:
        op.add_column('translations', sa.Column('project_id', sa.String(36), nullable=True))
    
    # Check if foreign key exists before adding
    foreign_keys = [fk['name'] for fk in inspector.get_foreign_keys('translations')]
    if 'fk_translations_project_id' not in foreign_keys:
        op.create_foreign_key(
            'fk_translations_project_id',
            'translations',
            'projects',
            ['project_id'],
            ['id'],
            ondelete='CASCADE'
        )


def downgrade() -> None:
    op.drop_constraint('fk_translations_project_id', 'translations', type_='foreignkey')
    op.drop_column('translations', 'project_id')
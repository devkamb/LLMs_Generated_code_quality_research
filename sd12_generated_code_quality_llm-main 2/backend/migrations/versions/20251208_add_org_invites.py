"""add organization invites

Revision ID: 20251208_add_org_invites
Revises: 20250613_add_organizations_projects
Create Date: 2025-12-08 20:30:45.123456

"""
from alembic import op
import sqlalchemy as sa
from datetime import datetime

# revision identifiers, used by Alembic.
revision = '20251208_add_org_invites'
down_revision = 'd3cfbf44a3c3'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'organization_invites',
        sa.Column('id', sa.String(36), primary_key=True),
        sa.Column('organization_id', sa.String(36), sa.ForeignKey('organizations.id', ondelete='CASCADE'), nullable=False),
        sa.Column('code', sa.String(255), nullable=False),
        sa.Column('created_by', sa.String(36), sa.ForeignKey('users.id', ondelete='CASCADE'), nullable=False),
        sa.Column('role', sa.String(50), nullable=False, server_default='member'),
        sa.Column('max_uses', sa.Integer(), nullable=True),
        sa.Column('uses', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('expires_at', sa.DateTime(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False, server_default=sa.func.now()),
    )
    op.create_index('ix_organization_invites_code', 'organization_invites', ['code'], unique=True)
    op.create_index('ix_organization_invites_org_id', 'organization_invites', ['organization_id'])


def downgrade() -> None:
    op.drop_index('ix_organization_invites_org_id', table_name='organization_invites')
    op.drop_index('ix_organization_invites_code', table_name='organization_invites')
    op.drop_table('organization_invites')

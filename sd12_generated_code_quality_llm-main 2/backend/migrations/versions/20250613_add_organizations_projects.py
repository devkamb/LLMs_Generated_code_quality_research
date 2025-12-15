"""Add organizations and projects

Revision ID: 20250613_orgs
Revises: 20251130_batch_id
Create Date: 2025-06-13

"""
from alembic import op
import sqlalchemy as sa

revision = '20250613_orgs'
down_revision = '20251130_batch_id'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Create organizations table
    op.create_table(
        'organizations',
        sa.Column('id', sa.String(36), primary_key=True),
        sa.Column('name', sa.String(255), nullable=False),
        sa.Column('slug', sa.String(255), nullable=False),
        sa.Column('owner_id', sa.String(36), sa.ForeignKey('users.id', ondelete='SET NULL'), nullable=True),
        sa.Column('billing_email', sa.String(255), nullable=True),
        sa.Column('stripe_customer_id', sa.String(255), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False, server_default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(), nullable=False, server_default=sa.func.now(), onupdate=sa.func.now()),
    )
    op.create_index('ix_organizations_slug', 'organizations', ['slug'], unique=True)
    op.create_index('ix_organizations_stripe_customer_id', 'organizations', ['stripe_customer_id'])

    # Create organization_members table
    op.create_table(
        'organization_members',
        sa.Column('id', sa.String(36), primary_key=True),
        sa.Column('organization_id', sa.String(36), sa.ForeignKey('organizations.id', ondelete='CASCADE'), nullable=False),
        sa.Column('user_id', sa.String(36), sa.ForeignKey('users.id', ondelete='CASCADE'), nullable=False),
        sa.Column('role', sa.String(50), nullable=False, server_default='member'),
        sa.Column('invited_at', sa.DateTime(), nullable=False, server_default=sa.func.now()),
        sa.Column('accepted_at', sa.DateTime(), nullable=True),
    )
    op.create_index('ix_organization_members_org_id', 'organization_members', ['organization_id'])
    op.create_index('ix_organization_members_user_id', 'organization_members', ['user_id'])
    

    # Create projects table
    op.create_table(
        'projects',
        sa.Column('id', sa.String(36), primary_key=True),
        sa.Column('organization_id', sa.String(36), sa.ForeignKey('organizations.id', ondelete='CASCADE'), nullable=False),
        sa.Column('name', sa.String(255), nullable=False),
        sa.Column('description', sa.Text(), nullable=True),
        sa.Column('default_source_lang', sa.String(100), nullable=True),
        sa.Column('default_target_lang', sa.String(100), nullable=True),
        sa.Column('is_archived', sa.Boolean(), server_default='0'),
        sa.Column('created_at', sa.DateTime(), nullable=False, server_default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(), nullable=False, server_default=sa.func.now(), onupdate=sa.func.now()),
    )
    op.create_index('ix_projects_org_id', 'projects', ['organization_id'])

    # Add project_id to translations table
    op.add_column('translations', sa.Column('project_id', sa.String(36), nullable=True))
    op.create_foreign_key(
        'fk_translations_project_id',
        'translations',
        'projects',
        ['project_id'],
        ['id'],
        ondelete='SET NULL'
    )
    op.create_index('ix_translations_project_id', 'translations', ['project_id'])


def downgrade() -> None:
    # Remove project_id from translations
    op.drop_index('ix_translations_project_id', table_name='translations')
    op.drop_constraint('fk_translations_project_id', 'translations', type_='foreignkey')
    op.drop_column('translations', 'project_id')

    # Drop tables in reverse order
    op.drop_index('ix_projects_org_id', table_name='projects')
    op.drop_table('projects')

    op.drop_index('ix_organization_members_user_id', table_name='organization_members')
    op.drop_index('ix_organization_members_org_id', table_name='organization_members')
    op.drop_table('organization_members')

    op.drop_index('ix_organizations_stripe_customer_id', table_name='organizations')
    op.drop_index('ix_organizations_slug', table_name='organizations')
    op.drop_table('organizations')

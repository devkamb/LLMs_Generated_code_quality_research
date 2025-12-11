"""merge organization invites branches

Revision ID: 53992cc72d61
Revises: 20251208_add_org_invites, 2e603cbc72e7
Create Date: 2025-12-10 15:16:21.700889

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = '53992cc72d61'
down_revision = ('20251208_add_org_invites', '2e603cbc72e7')
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
